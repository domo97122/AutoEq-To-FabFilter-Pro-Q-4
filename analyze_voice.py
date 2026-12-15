#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_voice.py — Analyse spectrale d'une prise de voix (téléphone / VoIP)
et génération d'une chaîne d'égalisation sur-mesure pour FabFilter Pro-Q 4.

Le script mesure le fichier, puis produit :

  1. un diagnostic chiffré (fréquences exactes des défauts) ;
  2. un tableau de réglages Pro-Q 4 (fréq / gain / Q / type & pente / mode) ;
  3. un bloc exportable en texte brut (bandes statiques uniquement) ;
  4. optionnellement un preset .ffp directement chargeable dans Pro-Q 4
     (via la conversion déjà utilisée par converter.py de ce dépôt).

Méthode (reproductible, tout est chiffré, rien n'est inventé) :
  - le fichier est ramené en mono 48 kHz ;
  - les trames de silence sont écartées par détection d'activité vocale (VAD) ;
  - un spectre moyen à long terme (LTAS) est calculé par moyennage de
    périodogrammes de Welch sur les trames actives ;
  - le LTAS est lissé à 1/6 d'octave puis comparé à une version lissée à
    1 octave : la différence ("excess") isole les résonances et bosses
    tonales du trend spectral général (équivalent d'un cepstre-lifter) ;
  - les pics de cet "excess" sont détectés par zone (pièce 200-600 Hz,
    médiums 1-4 kHz, sibilances 5-9 kHz) avec leur Q estimé à mi-prominence ;
  - la variabilité temporelle de chaque résonance est mesurée trame par
    trame, ce qui décide du mode Pro-Q 4 : Statique, Dynamic EQ ou
    Spectral Dynamics (avec seuil calculé sur la distribution de niveau).

Dépendances : numpy, scipy (soundfile optionnel mais recommandé).
    pip install numpy scipy soundfile

Exemples :
    python3 analyze_voice.py voix.wav
    python3 analyze_voice.py voix.wav --json mesures.json
    python3 analyze_voice.py voix.wav --ffp "Voix telephone.ffp"
    python3 analyze_voice.py voix.wav --voice female --dense
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy import signal

EPS = 1e-20
TARGET_SR = 48000
FRAME = 2048          # ~42,7 ms à 48 kHz
HOP = 512             # 75 % de recouvrement
NFFT = 8192           # résolution 5,86 Hz
F_GRID_MIN = 40.0
F_GRID_MAX = 16000.0
GRID_POINTS_PER_OCT = 48

# Seuils d'interprétation (documentés, utilisés dans le diagnostic).
EXCESS_MIN_DB = 1.5       # en dessous : on considère que ce n'est pas un défaut audible
EXCESS_STRONG_DB = 3.0    # au dessus : défaut franc
DELTA_NIVEAU_DYNAMIC_DB = 3.0  # écart d'excès entre trames fortes et calmes
                               # au delà duquel Dynamic EQ est préférable au statique


# --------------------------------------------------------------------------- #
# 1. Chargement / conditionnement
# --------------------------------------------------------------------------- #
def load_audio(path: str | Path) -> tuple[np.ndarray, int, int, str]:
    """Charge un fichier audio -> (mono float64, sr, nb canaux source, lib utilisée)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fichier introuvable : {p}")

    # soundfile gère wav/flac/ogg/aiff et évite les pièges d'échelle de scipy
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(p), always_2d=True, dtype="float64")
        return data.mean(axis=1), int(sr), int(data.shape[1]), f"soundfile {sf.__version__}"
    except ImportError:
        pass
    except Exception as exc:  # format non géré par libsndfile (mp3/m4a...)
        raise RuntimeError(
            f"Lecture impossible via soundfile ({exc}).\n"
            "Convertissez en WAV mono/stéréo PCM :\n"
            f'  ffmpeg -i "{p}" -ac 1 -ar 48000 voix.wav'
        ) from exc

    # Repli : module standard scipy
    from scipy.io import wavfile

    sr, raw = wavfile.read(str(p))
    x = np.asarray(raw)
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max + 1)
    elif x.dtype.kind == "u":
        x = (x.astype(np.float64) - 128.0) / 128.0
    else:
        x = x.astype(np.float64)
    channels = 1 if x.ndim == 1 else x.shape[1]
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr), channels, "scipy.io.wavfile"


def prepare(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Mono -> retrait DC -> resampling 48 kHz (polyphase, sans aliasing)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        x = signal.resample_poly(x, TARGET_SR // g, int(sr) // g)
        sr = TARGET_SR
    peak = np.max(np.abs(x)) or 1.0
    if peak > 1.0:  # sécurité si le fichier a été normalisé en dBFS > 0
        x = x / peak
    return x, sr


# --------------------------------------------------------------------------- #
# 2. Outils d'analyse spectrale
# --------------------------------------------------------------------------- #
def frame_signal(x: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    n = 1 + max(0, (len(x) - frame) // hop)
    if n <= 0:
        raise RuntimeError("Fichier trop court pour l'analyse (< 43 ms).")
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def power_spectrograms(frames: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Puissance par bin (échelle dBFS réelle) pour chaque trame.

    P_k = |X_k|² / (N · Σw²) : la somme des bins d'une trame donne sa puissance
    totale, donc 10·log10(Σ P_k) = niveau RMS de la trame en dBFS.
    """
    w = signal.get_window("hann", frames.shape[1], fftbins=True)
    spec = np.fft.rfft(frames * w[None, :], n=NFFT, axis=1)
    psd = (np.abs(spec) ** 2) / (NFFT * np.sum(w**2))
    psd[:, 1:-1] *= 2.0
    freqs = np.fft.rfftfreq(NFFT, 1.0 / sr)
    return psd, freqs


def lpc_envelope(x: np.ndarray, sr: int, order: int = 14,
                 fs_lpc: int = 8000, n_points: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Enveloppe spectrale moyenne par codage prédictif linéaire (LPC).

    Le LPC modélise le filtre du conduit vocal, donc il ignore la structure
    harmonique de l'excitation : c'est le seul moyen fiable de mesurer une
    résonance de pièce à 250-600 Hz sans être trompé par le peigne des
    harmoniques (espacement = F0), qu'un simple lissage d'octave ne supprime pas.
    """
    from math import gcd

    from scipy.linalg import solve_toeplitz

    g = gcd(int(sr), fs_lpc)
    y = signal.resample_poly(np.asarray(x, dtype=np.float64), fs_lpc // g, int(sr) // g)

    win = int(0.040 * fs_lpc)
    hop = int(0.020 * fs_lpc)
    if len(y) < win + hop:
        raise RuntimeError("signal trop court pour le LPC")

    seg = frame_signal(y, frame=win, hop=hop)
    rms_db = 20 * np.log10(np.sqrt(np.mean(seg**2, axis=1)) + EPS)
    active = rms_db > max(np.percentile(rms_db, 10) + 10.0, np.percentile(rms_db, 95) - 30.0)
    if active.sum() < 20:
        # signal à niveau quasi constant (pas de pauses) : le seuil adaptatif
        # rejette tout, on retombe sur la moitié la plus énergétique des trames.
        active = rms_db > np.percentile(rms_db, 50) - 3.0

    hann = np.hanning(win)
    log_env = None
    f_axis = None
    count = 0
    for s in seg[active]:
        s = (s - np.mean(s)) * hann
        if np.sum(s**2) <= 0:
            continue
        r = np.correlate(s, s, mode="full")[win - 1: win + order + 1].copy()
        if r[0] <= 0:
            continue
        r[0] *= 1.0001  # correction de bruit blanc : stabilise Levinson
        try:
            a = solve_toeplitz((r[:order], r[:order]), -r[1: order + 1])
        except Exception:
            continue
        if not np.all(np.isfinite(a)):
            continue
        a_full = np.concatenate(([1.0], a))
        w_axis, h = signal.freqz([1.0], a_full, worN=n_points, fs=fs_lpc)
        env = 20 * np.log10(np.abs(h) + EPS)
        if log_env is None:               # la longueur vient de freqz, pas d'une supposition
            log_env = np.zeros_like(env)
            f_axis = w_axis
        if env.shape != log_env.shape:    # sécurité : jamais de broadcast silencieux
            continue
        log_env += env
        count += 1
    if count == 0 or log_env is None or f_axis is None:
        raise RuntimeError("aucune trame exploitable pour le LPC")
    log_env /= count
    log_env -= np.max(log_env)  # niveau relatif : seule la forme nous intéresse
    return f_axis, log_env


def frac_octave_smooth(freqs: np.ndarray, db: np.ndarray, width_oct: float) -> np.ndarray:
    """Lissage fractionnaire d'octave (noyau gaussien en log2(f), largeur variable)."""
    x = np.log2(freqs)
    out = np.empty_like(db)
    half = width_oct / 2.0
    sigma = max(width_oct / 2.355, 1e-6)
    for i, xi in enumerate(x):
        lo = np.searchsorted(x, xi - half, side="left")
        hi = np.searchsorted(x, xi + half, side="right")
        if hi - lo < 2:
            out[i] = db[i]
            continue
        wgt = np.exp(-0.5 * ((x[lo:hi] - xi) / sigma) ** 2)
        out[i] = float(np.sum(db[lo:hi] * wgt) / np.sum(wgt))
    return out


def frac_octave_smooth_var(freqs: np.ndarray, db: np.ndarray,
                           widths: np.ndarray) -> np.ndarray:
    """Lissage d'octave à largeur variable par point (noyau gaussien en log2 f)."""
    x = np.log2(freqs)
    out = np.empty_like(db)
    for i, xi in enumerate(x):
        half = widths[i] / 2.0
        sigma = max(widths[i] / 2.355, 1e-6)
        lo = np.searchsorted(x, xi - half, side="left")
        hi = np.searchsorted(x, xi + half, side="right")
        if hi - lo < 2:
            out[i] = db[i]
            continue
        wgt = np.exp(-0.5 * ((x[lo:hi] - xi) / sigma) ** 2)
        out[i] = float(np.sum(db[lo:hi] * wgt) / np.sum(wgt))
    return out


def comb_immune_widths(freqs: np.ndarray, f0: float, k: float = 1.6,
                       wmin: float = 1.0 / 6.0, wmax: float = 1.0) -> np.ndarray:
    """Largeur de lissage couvrant au moins 2 raies harmoniques.

    Sous ~600 Hz, les harmoniques (espacées de F0) créent un peigne qui survit
    à un lissage de 1/6 d'octave et fabrique de fausses bosses tous les F0.
    On élargit donc le lissage pour moyenner plusieurs raies : la résonance
    réapparaît centrée, au prix d'une précision de l'ordre de 1/12 d'octave.
    """
    f0 = max(f0, 40.0)
    widths = np.empty_like(freqs, dtype=float)
    for i, f in enumerate(freqs):
        if f > k * f0 * 1.05:
            widths[i] = math.log2((f + k * f0) / (f - k * f0))
        else:
            widths[i] = wmax
    return np.clip(widths, wmin, wmax)


def band_power_db(power_ltas: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs <= hi)
    if not np.any(m):
        return float("-inf")
    return float(10.0 * np.log10(np.sum(power_ltas[m]) + EPS))


def band_series_db(psd: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    m = (freqs >= lo) & (freqs <= hi)
    return 10.0 * np.log10(np.sum(psd[:, m], axis=1) + EPS)


def median_f0(x: np.ndarray, sr: int, active_idx: np.ndarray, frames: np.ndarray) -> float:
    """F0 médian par autocorrélation sur les trames voisées (60-400 Hz)."""
    f0s = []
    lo_lag = int(sr / 400.0)
    hi_lag = int(sr / 60.0)
    for i in active_idx[:: max(1, len(active_idx) // 120)]:
        seg = frames[i]
        spec = np.fft.rfft(seg, n=2 * len(seg))
        ac = np.fft.irfft(np.abs(spec) ** 2)[: len(seg)]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        hi_lag_i = min(hi_lag, len(ac) - 1)
        if hi_lag_i <= lo_lag + 2:
            continue
        window = ac[lo_lag:hi_lag_i]
        lag = lo_lag + int(np.argmax(window))
        if ac[lag] > 0.30:  # trame suffisamment périodique = voisée
            f0s.append(sr / lag)
    return float(np.median(f0s)) if f0s else 0.0


def estimate_q(freqs: np.ndarray, curve: np.ndarray, i_peak: int, height: float) -> float:
    """Q estimé à mi-hauteur (largeur à -50 % de la bosse) : Q = f0 / BW."""
    if height <= 0:
        return 1.0
    thr = height / 2.0
    lo = i_peak
    while lo > 0 and curve[lo] > thr:
        lo -= 1
    hi = i_peak
    while hi < len(curve) - 1 and curve[hi] > thr:
        hi += 1
    bw = freqs[hi] - freqs[lo]
    if bw <= 0:
        return 1.0
    return float(np.clip(freqs[i_peak] / bw, 0.5, 14.0))


def find_bumps(curve: np.ndarray, grid: np.ndarray, lo: float, hi: float,
               min_prom: float = EXCESS_MIN_DB, max_n: int = 3,
               min_sep_hz: float | None = None) -> list[dict]:
    """Détecte les bosses tonales (résonances) dans une zone de fréquences."""
    m = (grid >= lo) & (grid <= hi)
    sub, gf = curve[m], grid[m]
    if len(sub) < 5:
        return []
    spacing = float(np.median(np.diff(grid))) or 1.0
    if min_sep_hz is None:
        step = float(np.median(np.diff(np.log2(grid))))
        min_sep_hz = (1.0 / 3.0) / step * spacing
    dist = max(1, int(round(min_sep_hz / spacing)))
    pk, props = signal.find_peaks(sub, prominence=min_prom, distance=dist)
    if len(pk) == 0:
        return []
    order = np.argsort(props["prominences"])[::-1][:max_n]
    out = []
    for k in order:
        i = int(pk[k])
        prom = float(props["prominences"][k])
        out.append({
            "freq": float(gf[i]),
            "excess_db": float(sub[i]),
            "prominence_db": prom,
            "q": estimate_q(gf, sub, i, prom),
        })
    out.sort(key=lambda d: d["freq"])
    return out


def excess_at(mean_psd: np.ndarray, freqs: np.ndarray, grid: np.ndarray,
              f: float, width_oct: float = 1.0 / 12.0) -> float:
    """Excès (bosse) à une fréquence donnée, pour un spectre moyen quelconque."""
    db = 10.0 * np.log10(mean_psd + EPS)
    g = np.interp(np.log2(grid), np.log2(np.maximum(freqs, 1e-9)), db)
    exc = frac_octave_smooth(grid, g, width_oct) - frac_octave_smooth(grid, g, 1.0)
    return float(exc[int(np.argmin(np.abs(grid - f)))])


def resonance_zones(ltas_grid_db: np.ndarray, excess: np.ndarray, grid: np.ndarray,
                    x: np.ndarray, sr: int, f0_hint: float = 0.0) -> tuple[dict, str]:
    """Détecte les résonances entre 200 Hz et 4 kHz.

    Deux outils, parce qu'aucun ne suffit seul :
      - 200-600 Hz : LTAS à lissage élargi au delà de l'espacement des
        harmoniques (le peigne de F0 fabrique sinon de fausses bosses tous les
        F0), avec amplitude recoupée sur la courbe fine ;
      - 600 Hz-4 kHz : enveloppe LPC, insensible au peigne, qui modélise le
        conduit vocal plutôt que l'excitation.
    Repli sur le LTAS lissé si le LPC échoue, avec avertissement explicite.
    """
    # --- zone 200-600 Hz : LTAS à lissage anti-peigne (le LPC y perd la résonance) ---
    f0 = f0_hint or 120.0
    widths = comb_immune_widths(grid, f0)
    coarse = frac_octave_smooth_var(grid, ltas_grid_db, widths)
    coarse_base = frac_octave_smooth_var(grid, ltas_grid_db, np.minimum(widths * 1.8, 2.0))
    exc_coarse = coarse - coarse_base
    fine = frac_octave_smooth(grid, ltas_grid_db, 1.0 / 12.0)
    fine_base = frac_octave_smooth(grid, ltas_grid_db, 1.0)
    exc_fine = fine - fine_base

    piece = find_bumps(exc_coarse, grid, 200, 600, min_prom=1.5, max_n=2, min_sep_hz=60)
    for b in piece:
        # Amplitude : deux estimateurs biaisés en sens inverse, on garde le
        # milieu. Le lissage large dilue la bosse (sous-estime) ; la courbe fine
        # mesure les harmoniques réellement boostées (sur-estime un peu).
        b["excess_lisse_db"] = b["excess_db"]
        lo, hi = b["freq"] / 2 ** 0.7, b["freq"] * 2 ** 0.7
        m = (grid >= lo) & (grid <= hi)
        if np.any(m):
            sub = exc_fine[m]
            pk, props = signal.find_peaks(sub, prominence=0.5,
                                          distance=max(1, int(30 / float(np.median(np.diff(grid))))))
            if len(pk):
                top = pk[np.argsort(props["prominences"])[::-1][:2]]
                b["excess_harmoniques_db"] = float(np.median(sub[top]))
                b["excess_db"] = float(0.5 * (b["excess_lisse_db"] + b["excess_harmoniques_db"]))
        b["resolution"] = "±1/12 oct (peigne F0 sous 600 Hz)"

    # Une bosse située sur la fondamentale (ou l'un de ses harmoniques) n'est pas
    # un défaut de pièce : c'est la voix elle-même. La couper amaigrit la prise.
    gardees, ecartees = [], []
    for b in piece:
        k = round(b["freq"] / f0) if f0 > 0 else 0
        # tolérance plus large sur la fondamentale : la hauteur bouge au cours
        # de la prise, une bosse à 8 % de F0 est encore la voix, pas la pièce.
        tol = 0.14 if k == 1 else 0.08
        if k >= 1 and abs(b["freq"] - k * f0) / (k * f0) < tol:
            b["ecartee_car"] = f"harmonique n°{k} de F0 ({k * f0:.0f} Hz)"
            ecartees.append(b)
        else:
            gardees.append(b)
    piece = gardees

    # --- zone 600 Hz - 4 kHz : enveloppe LPC (insensible au peigne) ---
    try:
        f_env, env_db = lpc_envelope(x, sr)
        keep = (f_env >= 300.0) & (f_env <= 3950.0)
        fe, ee = f_env[keep], env_db[keep]
        exc_lpc = frac_octave_smooth(fe, ee, 1.0 / 12.0) - frac_octave_smooth(fe, ee, 1.0)
        bas_med = find_bumps(exc_lpc, fe, 600, 1000, min_prom=2.0, max_n=2, min_sep_hz=60)
        meds = find_bumps(exc_lpc, fe, 1000, 4000, min_prom=2.0, max_n=3, min_sep_hz=180)
        methode = "LPC (600 Hz-4 kHz) + LTAS anti-peigne (200-600 Hz)"
    except Exception as exc:
        print(f"[avertissement] enveloppe LPC indisponible ({exc}) — repli sur le "
              f"LTAS, la précision sous 1 kHz sera moindre.", file=sys.stderr)
        bas_med = find_bumps(excess, grid, 600, 1000, min_prom=2.0, max_n=2)
        meds = find_bumps(excess, grid, 1000, 4000, min_prom=2.0, max_n=3)
        methode = "LTAS seul (repli)"
    return ({"piece": piece, "bas_mediums": bas_med, "mediums": meds,
             "ecartees_harmoniques": ecartees}, methode)


# --------------------------------------------------------------------------- #
# 3. Mesures
# --------------------------------------------------------------------------- #
@dataclass
class Measurement:
    fichier: str
    duree_s: float
    sr_source: int
    canaux: int
    lib: str
    niveau_moyen_dbfs: float
    crete_dbfs: float
    voix_active_pct: float
    snr_db: float
    f0_hz: float
    tilt_db_par_oct: float
    methode_resonances: str = "LPC"
    zones: dict = field(default_factory=dict)
    sibilance: dict = field(default_factory=dict)
    air: dict = field(default_factory=dict)
    corps: dict = field(default_factory=dict)
    bande_passante: dict = field(default_factory=dict)


def measure(path: str | Path, voice: str = "auto") -> Measurement:
    x, sr, channels, lib = load_audio(path)
    sr_source = sr                       # conserve la FE d'origine pour le rapport
    x, sr = prepare(x, sr)
    duration = len(x) / sr

    frames = frame_signal(x)
    psd, freqs = power_spectrograms(frames, sr)
    frame_rms_db = 10.0 * np.log10(np.sum(psd, axis=1) + EPS)

    # --- VAD : seuil adaptatif au plancher de bruit ---
    noise_pct = float(np.percentile(frame_rms_db, 10))
    loud = float(np.percentile(frame_rms_db, 95))
    vad_thr = max(noise_pct + 10.0, loud - 30.0)
    active = frame_rms_db > vad_thr
    if active.sum() < 8:  # garde-fou : enregistrement très compressé / continu
        vad_thr = float(np.percentile(frame_rms_db, 40))
        active = frame_rms_db > vad_thr
    active_idx = np.flatnonzero(active)

    power_ltas = psd[active].mean(axis=0)
    quiet = frame_rms_db <= noise_pct + 3.0
    noise_ltas = psd[quiet].mean(axis=0) if quiet.sum() >= 3 else psd[frame_rms_db <= noise_pct + 6].mean(axis=0)

    snr = band_power_db(power_ltas, freqs, 200, 4000) - band_power_db(noise_ltas, freqs, 200, 4000)

    # --- grille log + LTAS lissé + "excess" ---
    n_grid = int(round(math.log2(F_GRID_MAX / F_GRID_MIN) * GRID_POINTS_PER_OCT)) + 1
    grid = np.logspace(math.log10(F_GRID_MIN), math.log10(min(F_GRID_MAX, sr / 2 * 0.98)), n_grid)
    ltas_db_at_bins = 10.0 * np.log10(power_ltas + EPS)
    ltas_grid = np.interp(np.log2(grid), np.log2(np.maximum(freqs, 1e-9)), ltas_db_at_bins)
    smooth = frac_octave_smooth(grid, ltas_grid, 1.0 / 6.0)
    baseline = frac_octave_smooth(grid, ltas_grid, 1.0)
    excess = smooth - baseline

    # --- F0 ---
    f0 = median_f0(x, sr, active_idx, frames)
    if voice == "male":
        f0_lo, f0_hi = 75.0, 180.0
    elif voice == "female":
        f0_lo, f0_hi = 150.0, 300.0
    else:
        f0_lo, f0_hi = 60.0, 350.0
    f0_used = f0 if f0_lo <= f0 <= f0_hi else float(np.median([f0_lo, f0_hi])) if f0 == 0 else f0

    # --- zones de défauts (enveloppe LPC = insensible au peigne harmonique) ---
    zones, methode = resonance_zones(ltas_grid, excess, grid, x, sr, f0_hint=f0)

    # Variabilité temporelle de chaque bosse -> Statique ou Dynamic EQ ?
    # On ne compare PAS le niveau de la bande au niveau global (cela mesure
    # surtout la dynamique des voyelles) mais la bosse à ses deux bandes
    # flanquantes : on isole ainsi "à quel point la résonance ressort", trame
    # par trame. Une résonance permanente = statique ; une résonance qui ne
    # ressort que sur certaines voyelles = dynamique.
    # Deux tiers de trames par niveau : si la bosse grandit quand la voix monte,
    # c'est une résonance dépendante du niveau -> Dynamic EQ (le seuil sert alors
    # à ne traiter que les voyelles fortes). Si elle est identique dans les deux
    # groupes, c'est une caractéristique permanente -> Statique.
    rms_act = frame_rms_db[active]
    q_lo, q_hi = np.percentile(rms_act, 10), np.percentile(rms_act, 35)
    l_lo, l_hi = np.percentile(rms_act, 65), np.percentile(rms_act, 90)
    quiet = (rms_act >= q_lo) & (rms_act <= q_hi)
    loud = (rms_act >= l_lo) & (rms_act <= l_hi)
    psd_quiet = psd[active][quiet].mean(axis=0) if quiet.sum() >= 5 else None
    psd_loud = psd[active][loud].mean(axis=0) if loud.sum() >= 5 else None

    for zone, bumps in zones.items():
        if zone == "ecartees_harmoniques":
            continue
        for b in bumps:
            f = b["freq"]
            core = band_series_db(psd[active], freqs, f / 2 ** (1 / 3), f * 2 ** (1 / 3))
            b["seuil_bande_dbfs"] = float(np.percentile(core, 65))
            b["niveau_bande_db"] = float(np.median(core))
            if psd_quiet is not None and psd_loud is not None:
                e_q = excess_at(psd_quiet, freqs, grid, f)
                e_l = excess_at(psd_loud, freqs, grid, f)
                b["excess_calme_db"] = e_q
                b["excess_fort_db"] = e_l
                b["delta_niveau_db"] = float(e_l - e_q)
            else:
                b["delta_niveau_db"] = 0.0

    # --- sibilances 5-9 kHz sur les trames de fricatives ---
    sib_series = band_series_db(psd[active], freqs, 5000, 9000)
    mid_series = band_series_db(psd[active], freqs, 1000, 4000)
    ratio = sib_series - mid_series
    # Les fricatives sont les seuls événements à forte énergie au dessus de 5 kHz :
    # on les sélectionne sur le niveau absolu de la bande (le critère de ratio
    # seul retient des trames quasi silencieuses au spectre déséquilibré).
    sib_mask = (sib_series >= np.percentile(sib_series, 90)) & \
               (frame_rms_db[active] > noise_pct + 12)
    sib = {"nb_trames": int(sib_mask.sum()),
           "ratio_median_db": float(np.median(ratio[sib_mask])) if sib_mask.any()
           else float(np.median(ratio))}
    if sib_mask.sum() >= 5:
        power_sib = psd[active][sib_mask].mean(axis=0)
        sib_db = 10.0 * np.log10(power_sib + EPS)
        sib_grid = np.interp(np.log2(grid), np.log2(np.maximum(freqs, 1e-9)), sib_db)
        s_smooth = frac_octave_smooth(grid, sib_grid, 1.0 / 12.0)
        s_base = frac_octave_smooth(grid, sib_grid, 1.0 / 2.0)
        s_excess = s_smooth - s_base
        bumps = find_bumps(s_excess, grid, 5200, 8800, min_prom=1.5, max_n=2)
        if not bumps:  # pas de pic net : on prend le maximum de la zone
            m = (grid >= 5200) & (grid <= 8800)
            i = int(np.argmax(s_excess[m]))
            bumps = [{"freq": float(grid[m][i]), "excess_db": float(s_excess[m][i]),
                      "prominence_db": float(s_excess[m][i]),
                      "q": estimate_q(grid[m], s_excess[m], i, float(s_excess[m][i]))}]
        peak = max(bumps, key=lambda d: d["excess_db"])
        sib.update({
            "freq": peak["freq"],
            "excess_db": peak["excess_db"],
            "q": peak["q"],
            "niveau_db": band_power_db(power_sib, freqs, 5000, 9000),
            "ecart_mid_db": band_power_db(power_sib, freqs, 5000, 9000)
                            - band_power_db(power_ltas, freqs, 1000, 4000),
        })
        # le seuil doit se situer dans la plage des sibilantes, pas dans celle
        # des voyelles : on le cale sur les trames de fricatives elles-mêmes.
        sib_series_band = band_series_db(psd[active][sib_mask], freqs,
                                         peak["freq"] / 2 ** (1 / 3), peak["freq"] * 2 ** (1 / 3))
        sib["seuil_bande_dbfs"] = float(np.percentile(sib_series_band, 30))
        sib["energie_totale_db"] = band_power_db(power_ltas, freqs, 5000, 9000)
    else:
        sib.update({"freq": None, "excess_db": 0.0, "q": 1.0})

    # --- air (10-16 kHz) vs référence de pente naturelle ---
    air_band = band_power_db(power_ltas, freqs, 10000, 14000)
    ref_3k = band_power_db(power_ltas, freqs, 2500, 3500)
    slope_ref = -6.0  # dB/octave : pente moyenne d'un LTAS de voix naturelle
    expected = ref_3k + slope_ref * math.log2(12000 / 3000)
    hf_ratio = band_power_db(power_ltas, freqs, 8000, 12000) - band_power_db(power_ltas, freqs, 4000, 6000)
    air = {
        "niveau_10_14k_db": air_band,
        "attendu_12k_db": expected,
        "deficit_db": float(expected - air_band),
        "pente_8_12k_vs_4_6k_db": float(hf_ratio),
        "bruit_10_14k_vs_signal_db": float(
            band_power_db(noise_ltas, freqs, 10000, 14000) - air_band
        ),
        "coupure_bande_hz": None,
    }
    # bande passante utile : dernière fréquence où le LTAS reste à moins de 35 dB
    # sous son maximum et au moins 6 dB au dessus du plancher de bruit
    ltas_peak = float(np.max(ltas_db_at_bins))
    noise_db = 10.0 * np.log10(noise_ltas + EPS)
    usable = (ltas_db_at_bins > ltas_peak - 35) & (ltas_db_at_bins > noise_db + 6)
    idx = np.flatnonzero(usable)
    if len(idx):
        air["coupure_bande_hz"] = float(freqs[idx[-1]])
    # un "manque d'air" n'est mesurable que si la source contient réellement
    # de l'énergie au dessus de 10 kHz ; sinon le déficit n'est que la
    # bande passante du codec, et un shelf ne ferait que remonter du souffle.
    air["mesurable"] = bool(air["coupure_bande_hz"] and air["coupure_bande_hz"] > 10500)

    # --- corps du bas vs carton : bandes définies RELATIVEMENT À F0 ---
    # Une bande fixe 80-160 / 220-550 n'a de sens que pour une voix masculine
    # grave. Sur une voix à F0 = 280 Hz, 80-160 Hz est vide par nature (aucune
    # fondamentale) et 220-550 Hz CONTIENT la fondamentale : couper là amaigrit
    # la voix au lieu de retirer du carton.
    corps_lo, corps_hi = 0.85 * f0_used, 1.6 * f0_used
    carton_lo, carton_hi = 1.6 * f0_used, 3.2 * f0_used
    e_corps = band_power_db(power_ltas, freqs, corps_lo, corps_hi)
    e_carton = band_power_db(power_ltas, freqs, carton_lo, carton_hi)
    # contenu réellement présent dans le grave (rumble / proximité)
    peak_db = float(np.max(ltas_db_at_bins[(freqs >= 200) & (freqs <= 4000)]))
    bas_db = band_power_db(power_ltas, freqs, 50, 150)
    rolloff = None
    usable_low = ltas_db_at_bins > peak_db - 35
    idx_low = np.flatnonzero((freqs >= 45) & (freqs <= 400) & usable_low)
    if len(idx_low):
        rolloff = float(freqs[idx_low[0]])
    corps = {
        "zone_corps_hz": [round(float(corps_lo)), round(float(corps_hi))],
        "zone_carton_hz": [round(float(carton_lo)), round(float(carton_hi))],
        "niveau_corps_db": float(e_corps),
        "niveau_carton_db": float(e_carton),
        "mud_index_db": float(e_carton - e_corps),
        "niveau_50_150_db": float(bas_db),
        "ecart_grave_au_pic_db": float(bas_db - peak_db),
        "rolloff_bas_hz": rolloff,
        "niveau_500_1k_db": band_power_db(power_ltas, freqs, 500, 1000),
        "niveau_1k_4k_db": band_power_db(power_ltas, freqs, 1000, 4000),
        "presence_index_db": float(band_power_db(power_ltas, freqs, 2000, 4000)
                                   - band_power_db(power_ltas, freqs, 500, 1000)),
    }

    # --- pente globale 500 Hz - 8 kHz ---
    m = (grid >= 500) & (grid <= 8000)
    tilt = float(np.polyfit(np.log2(grid[m]), smooth[m], 1)[0]) if m.sum() > 2 else -6.0

    return Measurement(
        fichier=Path(path).name,
        duree_s=duration,
        sr_source=sr_source,
        canaux=channels,
        lib=lib,
        niveau_moyen_dbfs=float(np.percentile(frame_rms_db[active], 50)),
        crete_dbfs=float(20 * np.log10(np.max(np.abs(x)) + EPS)),
        voix_active_pct=float(100.0 * active.mean()),
        snr_db=float(snr),
        f0_hz=float(f0),
        tilt_db_par_oct=tilt,
        methode_resonances=methode,
        zones=zones,
        sibilance=sib,
        air=air,
        corps=corps,
        bande_passante={"f0_utilise_hz": f0_used, "plancher_bruit_dbfs": noise_pct},
    )


# --------------------------------------------------------------------------- #
# 4. Conception de la chaîne Pro-Q 4
# --------------------------------------------------------------------------- #
@dataclass
class Band:
    role: str
    freq: float
    gain: float
    q: float
    ftype: str
    mode: str = "Statique"
    dynamique_db: float = 0.0
    seuil_db: float | None = None
    densite: int | None = None
    note: str = ""
    n: int = 0


def design_chain(m: Measurement) -> tuple[list[Band], list[str]]:
    """Construit les bandes à partir des mesures. Retourne (bandes, remarques)."""
    bands: list[Band] = []
    notes: list[str] = []
    f0 = m.bande_passante["f0_utilise_hz"] or 100.0
    snr = m.snr_db
    noisy = snr < 25.0

    # --- 1. Coupe-bas : sous la fondamentale, jamais dedans ---
    # La coupe est calculée sur F0 *et* sur le contenu réellement présent :
    # inutile de couper à 130 Hz une voix dont le grave s'arrête déjà à 200 Hz,
    # et dangereux de couper près d'une fondamentale à 280 Hz.
    rolloff = m.corps.get("rolloff_bas_hz")
    if rolloff and rolloff > 150:
        hpf = 70.0
        note_hpf = (f"aucun contenu sous ~{rolloff:.0f} Hz : coupe de sécurité à 70 Hz "
                    f"(F0 = {f0:.0f} Hz, marge de {f0 / 70:.1f} octave)")
    else:
        hpf = float(np.clip(round(f0 * 0.55 / 5) * 5, 55, 110))
        note_hpf = f"F0 mesuré {f0:.0f} Hz → coupe à 0,55×F0"
    bands.append(Band("Coupe-bas (rumble / proximité)", hpf, 0.0, 0.707,
                      "Low Cut 18 dB/oct", "Statique", note=note_hpf))

    # --- 2. Bas-médiums : décisions relatives à F0 ---
    mud = m.corps["mud_index_db"]
    c_lo, c_hi = m.corps["zone_carton_hz"]
    centre_carton = float(np.clip(round(math.sqrt(c_lo * c_hi)), 200, 900))
    if mud > 6.0:
        bands.append(Band("Anti-carton (bas-médiums)", centre_carton, 0.0, 1.0,
                          "Bell", "Dynamic EQ", dynamique_db=-2.5,
                          seuil_db=round(m.niveau_moyen_dbfs + 2),
                          note=f"index carton {mud:+.1f} dB entre {c_lo}-{c_hi} Hz : "
                               "Dynamic EQ pour ne pas amaigrir les voyelles calmes"))
    # Corps : la fondamentale est faible par rapport à la zone de présence
    corps_gap = m.corps["niveau_corps_db"] - m.corps["niveau_1k_4k_db"]
    if corps_gap < -14.0:
        shelf_f = float(np.clip(round(1.2 * f0 / 5) * 5, 80, 220))
        bands.append(Band("Corps (assise de la fondamentale)", shelf_f, 2.5, 0.7,
                          "Low Shelf", "Statique",
                          note=f"fondamentale {abs(corps_gap):.0f} dB sous la zone "
                               f"1-4 kHz : +2,5 dB à 1,2×F0"))

    # --- 3. Résonances de pièce 200-600 Hz ---
    for b in m.zones["piece"]:
        cut = -float(np.clip(b["excess_db"] * 0.6, 1.0, 6.0))
        dyn = b.get("delta_niveau_db", 0.0) > DELTA_NIVEAU_DYNAMIC_DB
        bands.append(Band("Anti-résonance de pièce", round(b["freq"]),
                          0.0 if dyn else cut,
                          round(min(b["q"], 9.0), 1), "Bell",
                          "Dynamic EQ" if dyn else "Statique",
                          dynamique_db=round(cut, 1) if dyn else 0.0,
                          seuil_db=round(b["seuil_bande_dbfs"]) if dyn else None,
                          note=(f"résonance +{b['excess_db']:.1f} dB sur "
                                f"{b.get('excess_lisse_db', b['excess_db']):.1f} dB lissé / "
                                f"{b.get('excess_harmoniques_db', b['excess_db']):.1f} dB "
                                f"sur les harmoniques")))

    # --- 4. Nasalité / agressivité 1-4 kHz ---
    for b in m.zones["mediums"]:
        cut = -float(np.clip(b["excess_db"] * 0.6, 1.0, 5.0))
        dyn = b.get("delta_niveau_db", 0.0) > DELTA_NIVEAU_DYNAMIC_DB
        bands.append(Band("Nasalité / agressivité", round(b["freq"]),
                          0.0 if dyn else cut,
                          round(min(b["q"], 8.0), 1), "Bell",
                          "Dynamic EQ" if dyn else "Statique",
                          dynamique_db=round(cut, 1) if dyn else 0.0,
                          seuil_db=round(b["seuil_bande_dbfs"]) if dyn else None,
                          note=(f"bosse +{b['excess_db']:.1f} dB ; excès "
                                f"{b.get('excess_calme_db', 0):+.1f} dB (calme) / "
                                f"{b.get('excess_fort_db', 0):+.1f} dB (fort)")))

    # --- 5. Sibilances ---
    s = m.sibilance
    if s.get("freq") and s.get("excess_db", 0) > 1.5:
        cut = -float(np.clip(s["excess_db"] * 0.7, 1.5, 6.0))
        broad = s["q"] < 1.2
        bands.append(Band("De-esseur (sibilances)", round(s["freq"]), 0.0,
                          round(min(max(s["q"], 0.9), 6.0), 1),
                          "High Shelf" if broad else "Bell",
                          "Spectral Dynamics" if broad else "Dynamic EQ",
                          dynamique_db=round(cut, 1),
                          seuil_db=round(s["seuil_bande_dbfs"]),
                          densite=45 if broad else None,
                          note=f"sibilance +{s['excess_db']:.1f} dB au dessus de la zone"))

    # --- 6. Air / haut du spectre ---
    air = m.air
    deficit = air["deficit_db"]
    cutoff = air["coupure_bande_hz"] or 0
    if deficit > 4.0 and air.get("mesurable"):
        boost = float(np.clip(deficit * 0.35, 1.0, 3.5))
        if noisy:
            boost = min(boost, 2.0)
        bands.append(Band("Air / ouverture", 11000.0, round(boost, 1), 0.7,
                          "High Shelf", "Statique",
                          note=f"déficit {deficit:.1f} dB vs pente naturelle"
                               + (" — limité à +2 dB : SNR faible" if noisy else "")))
    if cutoff and cutoff < 12000:
        notes.append(f"Le contenu utile s'arrête vers {cutoff/1000:.1f} kHz : la source est "
                     "bande-limitée (codec téléphonique / VoIP). Un shelf d'air au delà "
                     "n'amplifiera que du bruit ; privilégier la restauration ou un "
                     "exciteur plutôt qu'un boost de Q.")
    if air["bruit_10_14k_vs_signal_db"] > -20:
        notes.append("Le plancher de bruit 10-14 kHz est proche du signal utile : "
                     "tout boost d'air sera accompagné d'un souffle audible.")

    # --- 7. High cut de sécurité si souffle large bande ---
    if noisy:
        bands.append(Band("High Cut (souffle)", 16000.0, 0.0, 0.707,
                          "High Cut 12 dB/oct", "Statique",
                          note="SNR faible : coupe fine pour domestiquer le souffle"))

    # --- numérotation + tri par fréquence ---
    bands.sort(key=lambda b: b.freq)
    for i, b in enumerate(bands, 1):
        b.n = i
    return bands, notes


# --------------------------------------------------------------------------- #
# 5. Rendu du rapport
# --------------------------------------------------------------------------- #
def short_type(ftype: str) -> str:
    """'Low Cut 18 dB/oct' -> 'Low Cut' ; 'Bell' -> 'Bell'."""
    if ftype.startswith("Low Cut"):
        return "Low Cut"
    if ftype.startswith("High Cut"):
        return "High Cut"
    if ftype.startswith("Low Shelf"):
        return "Low Shelf"
    if ftype.startswith("High Shelf"):
        return "High Shelf"
    return "Bell"


def ffp_code(ftype: str) -> str:
    """Code de filtre attendu par converter.py de ce dépôt.

    converter.py associe : PK->0 (Bell), LSC->1 (Low Shelf), LP->2 (Low Cut),
    HSC->3 (High Shelf), HP->4 (High Cut). On suit cette table pour que le
    preset généré contienne bien un Low Cut (et non un High Cut) : dans ce
    dépôt, "LP" désigne le Low Cut.
    """
    return {"Low Cut": "LP", "High Cut": "HP", "Bell": "PK",
            "Low Shelf": "LSC", "High Shelf": "HSC"}[short_type(ftype)]


def is_cut(ftype: str) -> bool:
    return short_type(ftype) in ("Low Cut", "High Cut")


def fmt(v: float, nd: int = 0) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def mode_cell(b: Band) -> str:
    if b.mode == "Statique":
        return "Statique"
    if b.mode == "Dynamic EQ":
        return f"Dynamic EQ — plage {fmt(b.dynamique_db,1)} dB, seuil ≈ {fmt(b.seuil_db or 0)} dBFS"
    return (f"Spectral Dynamics — plage {fmt(b.dynamique_db,1)} dB, "
            f"seuil ≈ {fmt(b.seuil_db or 0)} dBFS, densité {b.densite or 45} %")


def diagnostic_lines(m: Measurement, bands: list[Band]) -> list[str]:
    """Top 3-5 des fréquences les plus problématiques, par zone mesurée."""
    items = []
    for b in m.zones["piece"]:
        items.append(("résonance de pièce", b))
    for b in m.zones["mediums"]:
        items.append(("nasalité / agressivité", b))
    if m.sibilance.get("freq"):
        items.append(("sibilance", {
            "freq": m.sibilance["freq"], "excess_db": m.sibilance["excess_db"],
            "q": m.sibilance["q"]}))
    for b in m.zones["bas_mediums"]:
        items.append(("carton (bas-médiums)", b))
    items.sort(key=lambda t: t[1]["excess_db"], reverse=True)
    items = items[:5]
    lines = []
    for i, (label, b) in enumerate(items, 1):
        lines.append(
            f"  {i}. {b['freq']:>7.0f} Hz   {label:<24} "
            f"+{b['excess_db']:.1f} dB au dessus du trend   (Q≈{b['q']:.1f})"
        )
    return lines


def render(m: Measurement, bands: list[Band], notes: list[str]) -> str:
    L: list[str] = []
    A = L.append
    A("=" * 78)
    A(" ANALYSE SPECTRALE — PRISE DE VOIX (téléphone / VoIP)")
    A("=" * 78)
    A(f" Fichier           : {m.fichier}")
    A(f" Durée             : {m.duree_s:.1f} s     Canaux source : {m.canaux}")
    if m.sr_source == TARGET_SR:
        A(f" Fréquence d'éch.  : {m.sr_source} Hz (aucun rééchantillonnage)")
    else:
        A(f" Fréquence d'éch.  : {m.sr_source} Hz -> {TARGET_SR} Hz pour l'analyse")
    A(f" Niveau moyen voix : {m.niveau_moyen_dbfs:.1f} dBFS   Crête : {m.crete_dbfs:.1f} dBFS")
    A(f" Voix active       : {m.voix_active_pct:.0f} % des trames")
    A(f" SNR 200 Hz-4 kHz  : {m.snr_db:.1f} dB" + ("   (bruité)" if m.snr_db < 25 else ""))
    A(f" F0 médian         : {m.f0_hz:.0f} Hz")
    A(f" Pente spectrale   : {m.tilt_db_par_oct:+.1f} dB/oct (500 Hz - 8 kHz)")
    A(f" Bande passante    : ~{ (m.air['coupure_bande_hz'] or 0)/1000:.1f} kHz")
    A("")
    A("-" * 78)
    A(" 1. DIAGNOSTIC RAPIDE — les fréquences qui posent problème")
    A("-" * 78)
    diag = diagnostic_lines(m, bands)
    if diag:
        L.extend(diag)
    else:
        A("  Aucune bosse > 1,5 dB détectée : la prise est déjà équilibrée.")
    A("")
    c = m.corps
    A(f"  Corps (0,85-1,6 x F0) : {c['zone_corps_hz'][0]}-{c['zone_corps_hz'][1]} Hz = "
      f"{c['niveau_corps_db']:.1f} dB")
    A(f"  Carton (1,6-3,2 x F0) : {c['zone_carton_hz'][0]}-{c['zone_carton_hz'][1]} Hz = "
      f"{c['niveau_carton_db']:.1f} dB  -> index carton {c['mud_index_db']:+.1f} dB")
    if c.get("rolloff_bas_hz"):
        A(f"  Contenu grave : rien d'exploitable sous ~{c['rolloff_bas_hz']:.0f} Hz "
          f"(50-150 Hz à {c['ecart_grave_au_pic_db']:+.1f} dB du pic)")
    A(f"  Présence 2-4 kHz vs 500 Hz-1 kHz : {m.corps['presence_index_db']:+.1f} dB")
    if m.sibilance.get("freq"):
        A(f"  Sibilances 5-9 kHz : pic à {m.sibilance['freq']:.0f} Hz, "
          f"+{m.sibilance['excess_db']:.1f} dB, écart au médium "
          f"{m.sibilance['ecart_mid_db']:+.1f} dB")
    if m.air.get("mesurable"):
        A(f"  Air 10-14 kHz : déficit {m.air['deficit_db']:+.1f} dB "
          f"(pente 8-12 kHz vs 4-6 kHz : {m.air['pente_8_12k_vs_4_6k_db']:+.1f} dB)")
    else:
        A(f"  Air 10-14 kHz : NON MESURABLE — la source s'arrête vers "
          f"{(m.air['coupure_bande_hz'] or 0)/1000:.1f} kHz (codec). "
          f"Aucun boost d'air ne créera l'information manquante.")
    for b in m.zones.get("ecartees_harmoniques", []):
        A(f"  (bosse à {b['freq']:.0f} Hz écartée : {b.get('ecartee_car', 'harmonique de F0')}"
          f" — ce n'est pas un défaut)")
    A("")
    A("-" * 78)
    A(" 2. TABLEAU DES RÉGLAGES — FABFILTER PRO-Q 4")
    A("-" * 78)
    A("| N° | Rôle | Fréquence | Gain | Q | Type & pente | Mode Pro-Q 4 |")
    A("|----|------|-----------|------|---|--------------|--------------|")
    for b in bands:
        if is_cut(b.ftype):
            gain = "—"
        elif b.mode != "Statique":
            # le gain statique reste à 0 : la profondeur est portée par la plage
            gain = f"0 / {b.dynamique_db:+.1f} (plage)"
        else:
            gain = f"{b.gain:+.1f} dB"
        q = f"{b.q:.2f}".replace(".", ",")
        A(f"| {b.n} | {b.role} | {b.freq:.0f} Hz | {gain} | {q} | "
          f"{b.ftype} | {mode_cell(b)} |")
    A("")
    for b in bands:
        if b.note:
            A(f"  bande {b.n} : {b.note}")
    if notes:
        A("")
        A("  Remarques :")
        for n in notes:
            A(f"   - {n}")
    A("")
    A("-" * 78)
    A(" 3. EXPORT — bandes statiques uniquement")
    A("-" * 78)
    A("Fréquence | Gain | Q | Type")
    for b in bands:
        if b.mode != "Statique":
            continue
        gain = "0" if is_cut(b.ftype) else f"{b.gain:.1f}"
        A(f"{b.freq:.0f} | {gain} | {b.q:.2f} | {short_type(b.ftype)}")
    A("")
    A("  Bonus — format texte lu directement par converter.py de ce dépôt")
    A("  (rappel de sa table : LP = Low Cut, HP = High Cut, PK = Bell, "
      "LSC / HSC = shelves) :")
    for b in bands:
        if b.mode != "Statique":
            continue
        gain = 0.0 if is_cut(b.ftype) else b.gain
        A(f"Filter {b.n}: ON {ffp_code(b.ftype)} Fc {b.freq:.0f} Hz Gain {gain:.1f} dB Q {b.q:.2f}")
    A("")
    return "\n".join(L)


# --- Encodages vérifiés du format .ffp de Pro-Q 4 (v4.1.3) ------------------ #
# Table des pentes : l'index est un flottant 0..10 (interpolation possible).
SLOPE_DB = [6, 12, 18, 24, 30, 36, 48, 72, 96]
# Table des formes (index entier) : 0 Bell, 1 Low Shelf, 2 Low Cut,
# 3 High Shelf, 4 High Cut, 5 Notch, 6 Band Pass, 7 Tilt Shelf...
SHAPE_CODE = {"Bell": 0, "Low Shelf": 1, "Low Cut": 2, "High Shelf": 3, "High Cut": 4}
Q_MIN, Q_MAX = 0.025, 40.0
# Seuil dynamique : valeur normalisée, avec 1.0 = "Auto" et 0.5 = -30 dB.
_THRESHOLD_ANCHORS = [(0.0, -90.0), (0.25, -45.0), (0.5, -30.0), (0.75, -15.0)]


def q_to_proq4(q: float) -> float:
    """Q -> valeur normalisée (échelle logarithmique 0.025 .. 40)."""
    q = max(Q_MIN, min(Q_MAX, float(q)))
    return (math.log(q) - math.log(Q_MIN)) / (math.log(Q_MAX) - math.log(Q_MIN))


def q_from_proq4(v: float) -> float:
    return math.exp(math.log(Q_MIN) + v * (math.log(Q_MAX) - math.log(Q_MIN)))


def slope_to_index(db_per_octave: float) -> float:
    """6/12/18/24... dB/oct -> index de pente (flottant, interpolable)."""
    best = min(range(len(SLOPE_DB)), key=lambda i: abs(SLOPE_DB[i] - db_per_octave))
    if abs(SLOPE_DB[best] - db_per_octave) < 1e-6 or best == len(SLOPE_DB) - 1:
        return float(best)
    nxt = best + 1
    frac = (db_per_octave - SLOPE_DB[best]) / (SLOPE_DB[nxt] - SLOPE_DB[best])
    return best + max(0.0, min(1.0, frac))


def threshold_to_proq4(dbfs: float) -> float:
    """Seuil en dBFS -> valeur normalisée du fichier .ffp."""
    if dbfs <= _THRESHOLD_ANCHORS[0][1]:
        return 0.0
    if dbfs >= _THRESHOLD_ANCHORS[-1][1]:
        return _THRESHOLD_ANCHORS[-1][0]
    for (n0, d0), (n1, d1) in zip(_THRESHOLD_ANCHORS, _THRESHOLD_ANCHORS[1:]):
        if d0 <= dbfs <= d1:
            return n0 + (dbfs - d0) / (d1 - d0) * (n1 - n0)
    return 0.5


def threshold_from_proq4(value: float) -> float | str:
    if value >= 0.999:
        return "Auto"
    for (n0, d0), (n1, d1) in zip(_THRESHOLD_ANCHORS, _THRESHOLD_ANCHORS[1:]):
        if n0 <= value <= n1:
            return d0 + (value - n0) / (n1 - n0) * (d1 - d0)
    return -90.0


def _num(v: float) -> str:
    """Format numérique proche des fichiers Pro-Q 4 (0.0, 2.0, 9.96578...)."""
    if abs(v - round(v)) < 1e-9:
        return f"{v:.1f}"
    return f"{v:.10g}"


def export_ffp(bands: list[Band], path: str, name: str = "", author: str = "",
               description: str = "", slope_override: float | None = None) -> None:
    """Écrit un preset .ffp complet (bandes statiques ET dynamiques).

    Les encodages proviennent du format vérifié de Pro-Q 4 :
      fréquence = log2(Hz) ; gain = dB bruts ; Q = normalisé log 0.025..40 ;
      seuil = normalisé (0.5 = -30 dB, 1.0 = Auto) ; plage dynamique = dB signés.
    Pour une bande dynamique, le gain statique reste à 0 et c'est la plage qui
    porte la profondeur : le gain effectif au dessus du seuil vaut Gain + Plage
    (convention observée sur des presets réels).
    """
    lines = ["[Preset]", "Signature=FQ4p", "Version=4"]
    if author:
        lines.append(f"Author={author}")
    if description:
        lines.append(f"Description={description}")
    lines.append("")
    lines.append("[Parameters]")

    for i in range(1, 25):
        b = bands[i - 1] if i <= len(bands) else None
        p: dict[str, str] = {
            "Used": "0.0", "Enabled": "0.0", "Frequency": "9.965784072875977",
            "Gain": "0.0", "Q": "0.5", "Shape": "0.0", "Slope": "2.0",
            "Stereo Placement": "2.0", "Speakers": "1.0",
            "Dynamic Range": "0.0", "Dynamics Enabled": "1.0", "Dynamics Auto": "1.0",
            "Threshold": "0.6666666865348816", "Attack": "50.0", "Release": "50.0",
            "External Side Chain": "0.0", "Side Chain Filtering": "0.0",
            "Side Chain Low Frequency": "3.321928024291992",
            "Side Chain High Frequency": "14.287712097167969",
            "Side Chain Audition": "0.0", "Spectral Enabled": "0.0",
            "Spectral Density": "50.0", "Solo": "0.0", "Spectral Tilt": "0.0",
        }
        if b is not None:
            shape = short_type(b.ftype)
            slope_db = slope_override
            if slope_db is None and is_cut(b.ftype):
                slope_db = float(b.ftype.split()[-2])  # "Low Cut 18 dB/oct" -> 18
            p.update({
                "Used": "1.0", "Enabled": "1.0",
                "Frequency": _num(math.log2(float(b.freq))),
                "Gain": _num(0.0 if b.mode != "Statique" else float(b.gain)),
                "Q": _num(q_to_proq4(b.q)),
                "Shape": _num(float(SHAPE_CODE[shape])),
                "Slope": _num(slope_to_index(slope_db if slope_db else 18.0)),
            })
            if b.mode in ("Dynamic EQ", "Spectral Dynamics"):
                p["Dynamics Enabled"] = "1.0"
                p["Dynamics Auto"] = "0.0"          # 0 = seuil explicite
                p["Threshold"] = _num(threshold_to_proq4(float(b.seuil_db or -30.0)))
                p["Dynamic Range"] = _num(float(b.dynamique_db))
                if b.mode == "Spectral Dynamics":
                    p["Spectral Enabled"] = "1.0"
                    p["Spectral Density"] = _num(float(b.densite or 50))
        for key in sorted(p):
            lines.append(f"Band {i} {key}={p[key]}")

    lines += [
        "Processing Mode=0.0", "Processing Resolution=1.0", "Character=0.0",
        "Gain Scale=1.0", "Output Level=0.0", "Output Pan=0.0", "Output Pan Mode=0.0",
        "Bypass=0.0", "Output Invert Phase=0.0", "Auto Gain=0.0",
        "Analyzer Show Pre-Processing=1.0", "Analyzer Show Post-Processing=0.0",
        "Analyzer Show External Spectrum=0.0", "Analyzer External Spectrum=-1.0",
        "Analyzer Range=1.0", "Analyzer Resolution=2.0", "Analyzer Speed=2.0",
        "Analyzer Tilt=3.0", "Analyzer Freeze=0.0", "Analyzer Show Collisions=1.0",
        "Spectrum Grab=1.0", "Display Range=2.0", "Receive Midi=0.0", "Solo Gain=0.0",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")

    n_dyn = sum(1 for b in bands if b.mode != "Statique")
    print(f"✓ Preset Pro-Q 4 écrit : {path} "
          f"({len(bands)} bandes dont {n_dyn} dynamique(s))")
    for b in bands:
        if b.mode != "Statique":
            print(f"    - bande {b.n} : {b.role} {b.freq:.0f} Hz — {b.mode}, "
                  f"seuil {b.seuil_db} {'dBFS' if isinstance(b.seuil_db, (int, float)) else ''}, "
                  f"plage {b.dynamique_db:+.1f} dB")


# --------------------------------------------------------------------------- #
# 6. CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Analyse spectrale d'une voix + chaîne d'EQ pour FabFilter Pro-Q 4.")
    ap.add_argument("audio", help="fichier audio (wav/flac/aiff mono ou stéréo)")
    ap.add_argument("--voice", choices=["auto", "male", "female"], default="auto",
                    help="registre attendu (aide à valider F0)")
    ap.add_argument("--json", metavar="FICHIER", help="écrit les mesures brutes en JSON")
    ap.add_argument("--ffp", metavar="FICHIER", help="écrit un preset Pro-Q 4 .ffp")
    ap.add_argument("--author", default="", help="auteur inscrit dans le .ffp")
    args = ap.parse_args(argv)

    try:
        m = measure(args.audio, args.voice)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2

    bands, notes = design_chain(m)
    print(render(m, bands, notes))

    if args.json:
        payload = {"mesures": asdict(m), "bandes": [asdict(b) for b in bands], "remarques": notes}
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"✓ Mesures écrites dans {args.json}")
    if args.ffp:
        export_ffp(bands, args.ffp, name=Path(args.audio).stem, author=args.author,
                   description=f"Analyse spectrale de {Path(args.audio).name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
