#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto-test de analyze_voice.py sur une voix de synthèse dont les défauts sont
CONNUS : si le détecteur ne retrouve pas les fréquences plantées, le script
n'est pas fiable. Aucun fichier externe requis.

    python3 tests/test_analyze_voice.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_voice import design_chain, measure, render  # noqa: E402

SR = 48000
DUR = 12.0
F0 = 120.0

# --- défauts plantés (Hz) ---
RESONANCE_PIECE = 287.0   # résonance de pièce 200-600 Hz
RESONANCE_NASALE = 1850.0  # nasalité 1-4 kHz
SIBILANCE = 6800.0        # sibilance 5-9 kHz
COUPURE_SOURCE = 7500.0   # bande limitée "codec téléphone"


def synth_voice(defauts: bool = True, f0_base: float = F0) -> np.ndarray:
    """Voix de synthèse avec défauts plantés, niveaux réalistes.

    Les fricatives sont calibrées 15 dB sous le niveau de voix (ordre de grandeur
    d'un "s" réel) : un test dont les sibilances seraient 55 dB trop faibles ne
    validerait pas les seuils de de-esseur.
    """
    rng = np.random.default_rng(7)
    t = np.arange(int(SR * DUR)) / SR
    x = np.zeros_like(t)
    x_fric = np.zeros_like(t)

    # --- segments voisés : harmoniques de F0 avec enveloppe et vibrato ---
    pos = 0.0
    while pos < DUR - 0.6:
        dur = rng.uniform(0.22, 0.45)
        n = int(dur * SR)
        tt = np.arange(n) / SR
        env = np.minimum(1.0, np.minimum(tt / 0.04, (dur - tt) / 0.06))
        f0i = f0_base * (1 + 0.012 * np.sin(2 * np.pi * 4.5 * tt) + rng.uniform(-0.06, 0.06))
        phase = 2 * np.pi * np.cumsum(f0i) / SR
        seg = np.zeros(n)
        for h in range(1, 40):
            fh = h * f0i
            amp = 1.0 / h ** 0.9
            # formants grossiers + pente naturelle
            amp *= 1 + 1.6 * np.exp(-((fh - 500) / 250) ** 2)
            amp *= 1 + 1.2 * np.exp(-((fh - 1500) / 400) ** 2)
            seg += amp * np.sin(h * phase + rng.uniform(0, 2 * np.pi))
        x[int(pos * SR):int(pos * SR) + n] += seg * env * 0.12
        pos += dur + rng.uniform(0.05, 0.14)

    # --- segments fricatifs / sibilants (bruit) ---
    pos = 1.0
    while pos < DUR - 0.4:
        dur = rng.uniform(0.05, 0.12)
        n = int(dur * SR)
        noise = rng.normal(0, 1, n)
        b, a = signal.butter(4, [4500 / (SR / 2), 9500 / (SR / 2)], btype="band")
        x_fric[int(pos * SR):int(pos * SR) + n] += signal.lfilter(b, a, noise)
        pos += rng.uniform(1.1, 2.0)

    # fricatives à -15 dB sous la voix, avec leur propre résonance plantée
    if defauts:
        b_s, a_s = signal.iirpeak(SIBILANCE / (SR / 2), 4.0)
        x_fric = x_fric + (10 ** (8.0 / 20) - 1.0) * signal.lfilter(b_s, a_s, x_fric)
    rms_v = np.sqrt(np.mean(x**2))
    rms_f = np.sqrt(np.mean(x_fric**2)) or 1.0
    x_fric *= (rms_v / rms_f) * 10 ** (-15.0 / 20)

    # --- les défauts, plantés par des filtres résonants ---
    if defauts:
        for f, gain_db, q in ((RESONANCE_PIECE, 7.0, 6.0),
                              (RESONANCE_NASALE, 7.0, 5.0)):
            b, a = signal.iirpeak(f / (SR / 2), q)
            # iirpeak normalise son pic à 0 dB : on ajoute la sortie du filtre
            # pondérée par (10^(g/20) - 1) pour créer un vrai pic de g dB.
            boost = 10 ** (gain_db / 20) - 1.0
            x = x + boost * signal.lfilter(b, a, x)

    # --- bande limitée téléphone + souffle ---
    sos = signal.butter(8, COUPURE_SOURCE / (SR / 2), btype="low", output="sos")
    x = signal.sosfilt(sos, x + x_fric)
    x += rng.normal(0, 0.0009, len(x))

    # petites pauses de silence
    for start in (2.6, 6.1, 9.4):
        s, e = int(start * SR), int((start + 0.35) * SR)
        x[s:e] *= 0.02
    return x / np.max(np.abs(x)) * 0.7


def check(label: str, found: float, planted: float, tol_pct: float) -> bool:
    err = abs(found - planted) / planted * 100 if found else 999
    ok = err <= tol_pct
    print(f"  [{'OK ' if ok else 'ÉCHEC'}] {label:<26} planté {planted:>7.0f} Hz  "
          f"détecté {found:>7.0f} Hz  (écart {err:4.1f} %, tol {tol_pct:.0f} %)")
    return ok


def main() -> int:
    x = synth_voice()
    wav = Path("/tmp/voix_synthetique.wav")
    from scipy.io import wavfile

    wavfile.write(str(wav), SR, (x * 32767).astype(np.int16))

    m = measure(wav)
    bands, notes = design_chain(m)
    print(render(m, bands, notes))

    print("=" * 78)
    print(" VALIDATION : le détecteur retrouve-t-il les défauts plantés ?")
    print("=" * 78)
    results = []

    piece = [b["freq"] for b in m.zones["piece"]]
    nasal = [b["freq"] for b in m.zones["mediums"]]
    results.append(check("Résonance de pièce", min(piece, key=lambda f: abs(f - RESONANCE_PIECE)) if piece else 0,
                         RESONANCE_PIECE, 3.0))
    results.append(check("Nasalité 1-4 kHz", min(nasal, key=lambda f: abs(f - RESONANCE_NASALE)) if nasal else 0,
                         RESONANCE_NASALE, 4.0))
    results.append(check("Sibilance 5-9 kHz", m.sibilance.get("freq") or 0, SIBILANCE, 5.0))

    f0_ok = abs(m.f0_hz - F0) / F0 < 0.05
    print(f"  [{'OK ' if f0_ok else 'ÉCHEC'}] {'F0 médian':<26} planté {F0:>7.0f} Hz  "
          f"détecté {m.f0_hz:>7.0f} Hz")
    results.append(f0_ok)

    cut = m.air["coupure_bande_hz"] or 0
    bp_ok = abs(cut - COUPURE_SOURCE) / COUPURE_SOURCE < 0.20
    print(f"  [{'OK ' if bp_ok else 'ÉCHEC'}] {'Bande passante':<26} planté {COUPURE_SOURCE:>7.0f} Hz  "
          f"détecté {cut:>7.0f} Hz")
    results.append(bp_ok)

    chain_ok = len(bands) >= 4 and any(b.mode != "Statique" for b in bands)
    print(f"  [{'OK ' if chain_ok else 'ÉCHEC'}] Chaîne générée : {len(bands)} bandes, "
          f"{sum(1 for b in bands if b.mode == 'Statique')} statiques")
    results.append(chain_ok)

    # --- faux positifs : une voix neutre ne doit pas être charcutée ---
    print("-" * 78)
    print(" CONTRÔLE DES FAUX POSITIFS : voix neutre (sans défaut planté)")
    print("-" * 78)
    x_neutre = synth_voice(defauts=False)
    wav_n = Path("/tmp/voix_neutre.wav")
    wavfile.write(str(wav_n), SR, (x_neutre * 32767).astype(np.int16))
    mn = measure(wav_n)
    bn, _ = design_chain(mn)

    coupes = [b for b in bn if b.gain < 0 and not b.ftype.startswith(("Low Cut", "High Cut"))]
    pire = min([b.gain for b in coupes], default=0.0)
    fp_ok = pire > -4.5
    print(f"  [{'OK ' if fp_ok else 'ÉCHEC'}] Coupe maximale sur voix neutre : "
          f"{pire:+.1f} dB (toléré jusqu'à -4,5 dB)")
    results.append(fp_ok)

    nb_piece = len(mn.zones["piece"])
    piece_ok = nb_piece <= 2
    print(f"  [{'OK ' if piece_ok else 'ÉCHEC'}] Bosses détectées 200-600 Hz : "
          f"{nb_piece} (toléré ≤ 2)")
    results.append(piece_ok)

    hpf_ok = any(b.ftype.startswith("Low Cut") for b in bn)
    print(f"  [{'OK ' if hpf_ok else 'ÉCHEC'}] Coupe-bas toujours présente")
    results.append(hpf_ok)

    # --- aller-retour .ffp : écrire puis RELIRE le preset ---
    from analyze_voice import (SHAPE_CODE, export_ffp, q_from_proq4,
                               slope_to_index, threshold_from_proq4)

    ffp = Path("/tmp/test_voix.ffp")
    export_ffp(bn, str(ffp), name="test", description="autotest")
    txt = ffp.read_text(encoding="utf-8")
    P = {}
    for line in txt.splitlines():
        if "=" in line and not line.startswith("["):
            k, v = line.split("=", 1)
            P[k.strip()] = v.strip()

    def band(i, key):
        return P[f"Band {i} {key}"]

    ok_all, details = True, []
    for b in bn:
        assert float(band(b.n, "Used")) == 1.0
        f_dec = 2 ** float(band(b.n, "Frequency"))
        gain_dec = float(band(b.n, "Gain"))
        q_dec = q_from_proq4(float(band(b.n, "Q")))
        shape_dec = int(round(float(band(b.n, "Shape"))))
        ok_f = abs(f_dec - b.freq) / b.freq < 1e-4
        ok_g = abs(gain_dec - (0.0 if b.mode != "Statique" else b.gain)) < 1e-6
        ok_q = abs(q_dec - b.q) / max(b.q, 1e-9) < 1e-3
        ok_s = shape_dec == SHAPE_CODE[b.ftype.split(" 18")[0]
                                      if b.ftype.startswith(("Low Cut", "High Cut"))
                                      else b.ftype.rsplit(" ", 1)[0]
                                      if not b.ftype.startswith(("Low Cut", "High Cut"))
                                      else "Low Cut"]
        ok_all &= ok_f and ok_g and ok_q and ok_s
        if not (ok_f and ok_g and ok_q and ok_s):
            details.append(f"bande {b.n}: f {f_dec:.0f}/{b.freq} g {gain_dec:+.2f}/{b.gain:+.2f}")

    # pente de la première bande (Low Cut) = 18 dB/oct -> index 2
    slope_dec = float(band(1, "Slope"))
    slope_ok = abs(slope_dec - slope_to_index(18.0)) < 1e-9

    # bande dynamique : seuil explicite (Auto = 0), plage négative, seuil relu correct
    dyn = [b for b in bn if b.mode != "Statique"]
    dyn_ok = True
    if dyn:
        d = dyn[0]
        dyn_ok = (float(band(d.n, "Dynamics Auto")) == 0.0
                  and float(band(d.n, "Dynamic Range")) < 0
                  and abs(threshold_from_proq4(float(band(d.n, "Threshold")))
                          - (d.seuil_db or 0)) < 1.5)
        details.append(f"dyn bande {d.n}: seuil relu "
                       f"{threshold_from_proq4(float(band(d.n, 'Threshold'))):.1f} dB")

    ffp_ok = ok_all and slope_ok and dyn_ok
    print(f"  [{'OK ' if ffp_ok else 'ÉCHEC'}] Preset .ffp relu : "
          f"{len(bn)} bandes, Low Cut shape={int(float(band(1,'Shape')))}, "
          f"pente={int(slope_dec)} ({18} dB/oct), "
          f"{len(dyn)} dynamique(s) avec seuil explicite")
    if details:
        print("        " + " | ".join(details))
    results.append(ffp_ok)

    # --- voix aiguë : ne jamais couper la fondamentale ---
    print("-" * 78)
    print(" RÉGRESSION : voix aiguë (F0 = 250 Hz) — la fondamentale ne doit pas")
    print(" être traitée comme une résonance de pièce")
    print("-" * 78)
    F0_AIGU = 250.0
    x_aigu = synth_voice(defauts=False, f0_base=F0_AIGU)
    wav_a = Path("/tmp/voix_aigue.wav")
    wavfile.write(str(wav_a), SR, (x_aigu * 32767).astype(np.int16))
    ma = measure(wav_a)
    ba, _ = design_chain(ma)
    f0_mes = ma.f0_hz
    proches = [b for b in ba if b.freq and abs(b.freq - f0_mes) / f0_mes < 0.10]
    f0_ok2 = not proches
    print(f"  [{'OK ' if f0_ok2 else 'ÉCHEC'}] F0 mesuré {f0_mes:.0f} Hz ; bandes à ±10 % : "
          f"{[(b.freq, b.gain) for b in proches] or 'aucune'}")
    results.append(f0_ok2)

    hpf_ok2 = all(b.freq < 0.6 * f0_mes for b in ba if b.ftype.startswith("Low Cut"))
    print(f"  [{'OK ' if hpf_ok2 else 'ÉCHEC'}] Coupe-bas sous 0,6x F0 "
          f"({[b.freq for b in ba if b.ftype.startswith('Low Cut')]} Hz)")
    results.append(hpf_ok2)

    pas_de_shelf_bas = not any(b.ftype == "Low Shelf" and b.freq < 0.8 * f0_mes for b in ba)
    print(f"  [{'OK ' if pas_de_shelf_bas else 'ÉCHEC'}] Pas de Low Shelf sous la fondamentale")
    results.append(pas_de_shelf_bas)

    print("-" * 78)
    print(f"  {sum(results)}/{len(results)} tests réussis")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
