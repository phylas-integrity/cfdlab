# Blockers

Entry format (KICKOFF Appendix A20):

```
## <criterion id> (<date>)
- Commands run: ...
- Outputs (with magnitudes): ...
- Hypotheses tested: ...
- Decision needed from human: ...
```

Phase criteria blocked for reference reasons only (human rule 3: dependents stay green): P03-C01, P03-C07.
Open items that need a human:

## ENV-uv-anaconda (2026-11-16)
- Commands run: `which -a uv`; `uv --version`; `mv .../anaconda3/envs/main/Scripts/uv.exe ...`;
  `C:\ProgramData\anaconda3\envs\main\python.exe -m pip install -U uv==0.13.8`.
- Outputs (with magnitudes): `/c/ProgramData/anaconda3/envs/main/Scripts/uv` (0.6.12) precedes
  `/c/users/visha/.local/bin/uv` (0.13.8) on PATH (entries 9 and 37). `mv` failed with
  "Permission denied". pip installed 0.13.8 into the user site instead (since uninstalled).
- Hypotheses tested: self update (refused, not a standalone install); winget (no such package);
  rename without admin rights (denied).
- Decision needed from human: in an administrator shell, run
  `C:\ProgramData\anaconda3\envs\main\python.exe -m pip install -U uv==0.13.8` (or remove that
  uv.exe). Until then any shell or hook that resolves `uv` to 0.6.12 fails pyproject's
  `required-version = "==0.13.8"`. This includes the stop-gate and format-py hooks after the restart.

## HARNESS-protect-paths-parse-error (2026-11-16)
- Commands run: invalid JSON (`C:\Work` with a single backslash) piped to
  `bash -x .claude/hooks/protect-paths.sh`.
- Outputs (with magnitudes): `jq: parse error: Invalid escape at line 1, column 60`, then
  `FILE=` and `exit 0`.
- Hypotheses tested: confirmed that the hook fails open when jq cannot parse its input. Valid
  JSON (json.dumps, as Claude Code sends) is handled correctly: 167 matrix cases pass.
- Decision needed from human (harness files are human-owned): optionally harden A12 to fail
  closed on a jq error, e.g. `FILE=$(jq -r '.tool_input.file_path // empty' | tr -d '\r') || { echo "Blocked: cannot parse hook input" >&2; exit 2; }`
  with `set -o pipefail`. Not applied: A12 was written verbatim as instructed.

## P02-C02 (2026-11-18): reference key hairer_wanner_rk4_imag_limit stays UNVERIFIED
- RESOLVED 2026-11-19: human chose branch (b); key VERIFIED by derivation (standing rule 1,
  docs/decisions/gates.md); block lifted with `gate.py --unblock 02 P02-C02`.
- Commands run: provenance-auditor session (WebSearch/WebFetch); SymPy check of |R(iy)|^2 - 1 for
  R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24; `uv run python scripts/guard_tests.py` (0 findings).
- Outputs (with magnitudes): read Hairer and Wanner, Solving ODEs II, 2nd ed. 1996, section IV.2, Thm 2.2
  (p. 16, Springer preview, doi:10.1007/978-3-642-05221-7): an order-p, p-stage explicit RK method has
  R(z) = 1 + z + ... + z^p/p!. SymPy: |R(iy)|^2 - 1 = y^6 (y^2 - 8) / 576, so the imaginary-axis limit is
  exactly 2 sqrt(2) = 2.8284271247461903. The page stating the RK4 imaginary-axis interval could not be read
  (Hairer's notes 403, Tuebingen chapter refused, Google Books quota 429, archive.org print-disabled).
- Hypotheses tested: primary text accessible online (refuted for the interval statement; confirmed for Thm 2.2).
- Decision needed from human: either (a) read HW II section IV.2 (or HNW I section IV.2) past p. 16 in a library
  copy and confirm the RK4 imaginary-axis statement, so the auditor can set value 2.8284271247461903, band 0,
  VERIFIED; or (b) approve Appendix G's derivation route for this key: the registry records Thm 2.2 (read) plus
  the derivation, and the P02-C02 test computes 2 sqrt(2) from R(z) without calling reference(). Until then the
  key stays UNVERIFIED and P02-C02 is built so that its test computes the limit analytically; if neither is
  decided by the Phase 02 gate, P02-C02 is blocked with gate.py --block.

## P03-C01 (2026-11-20): toro2009_table4_1 and toro2009_table4_2 UNVERIFIED (rule 2, kind reference)
- Commands run: provenance-auditor session (WebSearch, WebFetch) in wt/p3p, then
  `uv run pytest tests/harness/test_provenance.py tests/harness/test_guard_selftest.py` (16 passed) and
  `uv run python scripts/guard_tests.py` (0 findings); merge 23fcea2.
- Outputs (with magnitudes): no value read. Toro 2009 3rd ed., section 4.3.3 starts at p. 129 (Springer TOC);
  Springer chapter-4 previews end at p. 116; Google Books refused every request (429, CAPTCHA, 403); archive.org
  copy is borrow-only; Toro's author and course pages hold no Table 4.1/4.2; arXiv:2005.04898 and arXiv:2412.03522
  print seven-test sets that are not stated to reprint the book's tables; Einfeldt et al. 1991 is closed access.
- Hypotheses tested: an open primary copy of Table 4.1/4.2 exists online (refuted for every source in the
  contract section 13 order).
- Decision needed from human: none required to continue (rule 3 keeps dependents green). To unblock, someone
  with library access reads Toro 2009, 3rd ed., Tables 4.1 and 4.2 (pp. 129-130); the auditor then records the
  values in the section 13 CSV schema and the conductor runs `gate.py --unblock 03 P03-C01`.

## P03-C07 (2026-11-20): toro2009_table4_1 UNVERIFIED (rule 2, kind reference)
- Same audit and outcome as P03-C01 above; no substitute key (einfeldt1991_123_problem) was readable, so the
  step R record keeps KEY = toro2009_table4_1 (phase03-contract-amendments item 11).
- Decision needed from human: as for P03-C01 (Table 4.1 only).

## P05-C07 (2026-11-20): ghia1982 UNVERIFIED (rule 2, kind reference)
- Commands run: provenance-auditor session in wt/p5p (merge 3b716e8); harness tests 32 passed; guard 0.
- Outputs (with magnitudes): no Ghia centerline value read. ScienceDirect 403, Elsevier API needs a key, OpenAlex
  closed, CiteSeerX 404, DTIC 403; archived AFOSR report a126405 has no centerline tables; Scribd and a GitHub gist
  were found but are not primary sources. botella_peyret1998 also UNVERIFIED (closed access), so the Re 1000 u_ref
  uses the half-digit term only (Phase 05 amendment rulings).
- Hypotheses tested: an open primary copy of Ghia, Ghia and Shin 1982 Tables I and II exists (refuted for every
  source tried).
- Decision needed from human: none to continue (rule 3). To unblock: a library read of J. Comput. Phys. 48 (1982)
  387-411, Tables I and II (Re 100 and 1000 columns); the auditor writes the CSVs and the conductor runs
  `gate.py --unblock 05 P05-C07`.

## P05-C11 (2026-11-20): chandrasekhar1961_ra_c.rigid_rigid and .rigid_rigid_k UNVERIFIED (rule 2, kind reference)
- Commands run: as for P05-C07. The free-free leaves are VERIFIED by derivation (rule 1: 27 pi^4/4 =
  657.5113644795165, pi/sqrt 2 = 2.221441469079183; Rayleigh 1916, Sci. Papers VI, paper 412, pp. 440-441).
- Outputs (with magnitudes): Chandrasekhar 1961 archive.org copies are borrow-only; Google Books quota (429);
  Reid and Harris 1958 closed access (OpenAlex), AIP 403.
- Hypotheses tested: an open primary copy of the rigid-rigid critical values exists (refuted).
- Decision needed from human: none to continue (rule 3). To unblock: a library read of Chandrasekhar 1961, chapter
  II table of critical Rayleigh numbers (rigid-rigid Ra_c and k_c), or Reid and Harris 1958.

## Note for P05-C09 (gpu, pending; no block): schafer_turek1996_2d2.c_l_max sources disagree
- The 1996 table interval for max C_L in 2D-2 is [0.99, 1.01]; Turek's group's Featflow 2014 data give 0.98657
  (level 6; web page prints 0.9859), below that interval. The leaf stays UNVERIFIED with both recorded. Decision
  needed from the human when C09 is scheduled on GPU: which source and band apply.

## P04-C10 (2026-11-23): tgv_compressible_reference UNVERIFIED (rule 2, kind reference)
- Commands run: provenance-auditor session in wt/p4p (merge into main after step 26); harness tests 32 passed;
  guard 0.
- Outputs (with magnitudes): no compressible E_k(t) table found. NASA/TM-2013-217850 (DeBonis) gives E_k(t) only as
  plots (Figs. 3, 9, 11). HiOCFD C3.5 (gamma 1.4, Pr 0.71, M0 0.10, Re 1600) names the incompressible spectral
  solution as its reference; HOW4 BS1 and HOW5 WS1 pages link the case PDF only. arXiv 1609.01277 (OpenSBLI) plots
  against the incompressible reference with no table.
- Hypotheses tested: an open, tabulated compressible TGV kinetic-energy history with a stated source exists
  (refuted for every source the contract names).
- Decision needed from human: none to continue (rule 3). Option to unblock: an amendment that compares P04-C10
  against the incompressible spectral solution (the reference C3.5 itself prescribes, already VERIFIED as
  hiocfd_tgv1600), with a Mach-effect band. Not taken by the conductor, because it changes what the criterion
  compares against.
- Resolved (human decision, 2026-11-23): the benchmark-named reference is used with a measured Ma^2 gap
  (docs/decisions/references.md, "P04-C10 reference"; Phase 04 amendment 10). Block lifted.

## P09-C11 (2026-11-24): richardson_zaki1954.n_low_re UNVERIFIED (rule 2, kind reference)
- Commands run: provenance-auditor session in wt/p9p (ba15a3c); harness tests 32 passed.
- Outputs (with magnitudes): ergun1952.viscous = 150 and .inertial = 1.75 VERIFIED (Chem. Eng. Prog. 48 (1952) p. 91,
  eqs. 12 and 13b, archive.org scan). Richardson and Zaki 1954 (Trans. Inst. Chem. Eng. 32, 35-53; reprint Chem. Eng.
  Res. Des. 75 (1997) S82-S100, doi:10.1016/S0263-8762(97)80006-8) not openly readable: ScienceDirect 403, Elsevier
  API metadata only, Wayback purchase page only, OpenAlex and Semantic Scholar closed, CORE 429, no archive.org
  volume; a Scribd user upload was found and not used (not a primary source).
- Hypotheses tested: an open primary copy of the 1954 article or the 1997 reprint exists (refuted).
- Decision needed from human: none to continue (rule 3). To unblock: a library read of the 1954 article or the 1997
  reprint (low-Re exponent n). Separately pending: OQ15' (Phase 09 contract section 17), the independent
  hindered-settling closure source; until both are resolved C11's keyed tests fail with UnverifiedReference.

## P05-C08 and P05-C09 (2026-11-25)
- Resolved 2026-11-27: option b selected by human ruling; D/h = 80 confirmation passed (Phase 05 amendment 28); blocks lifted.: DFG 2D-1 drag outside the selection rule after 3 debug cycles (kind other)
- Commands run: debugger sessions in wt/p5dbg (cycles 1-3; commits 6bb314b, 23783e2, unmerged); verifier V1
  (cycle 2, REJECTED under S1 (ii)); Phase 05 amendments 22, 23, 26.
- Outputs (with magnitudes): D/h = 40 c_D / c_L against 5.58 +/- 0.01 / 0.0107 +/- 0.0003: a3 (selected by S1)
  5.61780 / 0.010221 (both outside); a5 5.59945 / 0.010564 (c_D outside; fails S1 (ii), order 2.24); b (exact CG
  forcing, slip at round-off) 5.58357 / 0.010772 (both inside; fails S1 (i) and S1 (ii) (order 2.75; corrected 2026-11-30), c_D 5.638 -> 5.574 -> 5.584 not
  monotone).
- Hypotheses tested: force-model slip (fixed by option b), projection leak (fixed by J P u~), kernel smearing
  (retraction calibrated on Couette); the residual non-monotone c_D under b is the regularized kernel's own error.
- Decision needed from human: whether to change the S1 selection rule. Options: (1) keep blocked; (2) select option
  b with a pre-registered confirmation run at D/h = 80 (b's c_D must stay inside the band at D/h = 40 and 80, with
  |c_D(80) - c_D(40)| below the band half-width), replacing criterion (i) for this case; (3) another rule you name.
  P05-C09 (gpu) follows the same decision. Until then Phase 05 cannot be marked (kind other), and Phases 7F and 10
  (depend on 05) stay red.

## P09-C11 (2026-11-26): wen_yu1966.c1, .c2, .voidage_exponent UNVERIFIED (rule 2, kind reference)
- Commands run: provenance-auditor session in wt/aud2 (bcb35c0); harness tests 32 passed; guard 0 findings.
- Outputs (with magnitudes): no Wen-Yu value read. archive.org no 1966 CEP issue or Symp. Ser. no. 62 item;
  HathiTrust search-only, no. 62 not digitized; NTRS/OSTI/OpenAlex no record, Crossref only the AIChE J. 12, 610
  paper, Google Books none; DTIC and HathiTrust full-text search 403; Scribd uploads not used.
- Hypotheses tested: an open primary copy of Chem. Eng. Prog. Symp. Ser. 62 (62) 100-111 exists (refuted).
- Decision needed from human: none to continue (rule 3). To unblock: a library read of pp. 100-111 (c1, c2,
  voidage exponent as printed); C11 stays reference-blocked (it is also blocked on richardson_zaki1954).

## P08-C08 (2026-11-26): ghia1982 UNVERIFIED (rule 2, kind reference)
- Commands run: provenance-auditor step P in wt/aud2 (84ad9ea); harness tests 32 passed; guard 0 findings.
- Outputs (with magnitudes): Phase 05 routes plus NTRS (70 Ghia records, none the article), arXiv 0, Unpaywall not
  OA, Semantic Scholar closed, Wayback purchase page only, no author copy found.
- Hypotheses tested: an open primary copy of JCP 48 (1982) 387-411, Tables I and II exists (refuted).
- Decision needed from human: none to continue (rule 3). To unblock: a library read as for P05-C07.

## P09-C05 (2026-11-26): dam-break front arrival outside the Martin-Moyce band (kind other)
- Commands run: step 11 (de5e392) gate test; debugger session wt/p9dbg, scratch only (C:\...\scratchpad\p9\,
  avw20.log and avw40.log); 0 of 3 cycles used because no in-scope remedy exists.
- Outputs (with magnitudes): T_h(Z) late by 0.02 to 0.27 against bands 0.005 to 0.085 at na20 and na40 (worst Z =
  1.11: +0.25 to +0.27; Z = 3.22 and 3.67: +0.18). Front-detection variants: 0 of 12 rows pass. Removing artificial
  viscosity on fluid-wall pairs (a free-slip floor) cuts the late-row error to +0.03 (na20) and +0.06 (na40) but
  still fails, and a free-slip wall is `# PHASE2:` in contract section 3.5.
- Hypotheses tested: front definition (against); no-slip wall friction via alpha viscosity (main cause, not
  sufficient); column setup and scales (against; history matches the prototype to 0.003); comparison consistency
  (the Z = 1.11 row contains the experiment's gate-release motion, unreachable from rest; 15 rows carry a 0.005
  reading-precision band rather than run-to-run scatter).
- Decision needed from human: (1) whether to bring a free-slip wall into Phase 09; (2) how to treat the
  gate-affected early rows and the 0.005 reading-precision bands (for example compare only rows with a two-series
  spread, or compare from Z >= a stated value). Until then P09-C05 blocks Phase 09 (kind other).
- Update 2026-11-28 (human ruling applied: free-slip wall plus spread rows; 6da4b84, 6a2426a, b138da5, amendment 17):
  the 6 reachable spread rows (Z = 1.22, 1.89, 2.33, 2.78, 3.22, 3.67) are late by +0.057, +0.026, +0.050, +0.054,
  +0.040, +0.030 at na20 (5 of 6 fail; 3.67 passes at its band edge) and +0.057, +0.030, +0.066, +0.079, +0.071,
  +0.065 at na40 (6 of 6 fail) against bands 0.01, 0.025, 0.035, 0.045, 0.035, 0.030. The na40 error exceeds the
  na20 error, so refinement moves away from the reference. Free slip removes viscous wall terms only; the
  continuity sum still uses zero wall velocity. No band, row, reference or solver change was made.
- Decision still needed from human: P09-C05 continues to block Phase 09 (kind other). Options include a
  different wall treatment (for example Adami 2012 extrapolated wall velocity in the continuity sum), a different
  validation reference, or withdrawing C05 from the Phase 09 gate.
- Update 2026-11-28 (human ruling: one Adami wall-velocity attempt, else withdraw; a82954e, amendment 18): with the
  extrapolated fluid velocity `v_w = sum_f v_f W_wf / sum_f W_wf` in the continuity sum of the free-slip wall, both
  na20 and na40 abort with "an active particle lies outside the bounded box" (fluid penetrates the wall; the
  extrapolated v_w includes the normal component), so no arrival time is produced (logs C:\...\scratchpad\p9\vw20.log,
  vw40.log). Outcome: C05 withdrawn from the Phase 09 gate as a known limitation (amendment 18). Measured gap of the
  last valid run (b138da5), T_h - T_ref at Z = 1.22, 1.89, 2.33, 2.78, 3.22, 3.67: na20 +0.057, +0.026, +0.050,
  +0.054, +0.040, +0.030; na40 +0.057, +0.030, +0.066, +0.079, +0.071, +0.065; bands 0.010, 0.025, 0.035, 0.045,
  0.035, 0.030. The a82954e wall-velocity change was reverted in 8437591 (no open defect).

## P09-C04 (2026-11-28): S-TVF Taylor-Green order fit outside 2 +/- 0.15 (kind other)
- Commands run: pre-registered spike S-TVF (n = 32, 48, 64; h = 3 dx; c0 = 10) on main code (wt/p9stvf at ec2d65d,
  no source change); debugger session, scratch only (C:\...\scratchpad\stvf\); 3 of 3 cycles used.
- Outputs (with magnitudes): main code errors 9.04e-2, 2.68e-2, 5.44e-3 (monotone, fitted order 3.99, local 3.00 and
  5.54); semi-discrete part -4.71e-2, -2.14e-2, -1.22e-2; momentum drift <= 1.0e-16; no neighbour-list overflow.
  Cycle 1 (Taylor-Green initial pressure through masses): order 3.57. Cycle 2 (A term removed): not monotone,
  5.54e-2, 3.85e-3, 1.22e-2. Cycle 3 (both): not monotone. 0 of 3 pass.
- Hypotheses tested: Adami 2013 A-term implementation (matches the paper; removing it does not help, and the exact
  (v~ - v).grad v form would break the round-off momentum test); time-integration contribution (adds -4.3e-2,
  -5.3e-3, +6.8e-3, bending the fit); particle disorder (background acceleration rms grows about 1/h, disorder about
  5% of h at fixed h/dx, an error floor near 1e-2).
- Decision needed from human: reformulate TVF (for example a disorder-controlled or shifted variant) or change the
  criterion (for example fixed h with h/dx refinement, or an error bound in place of an order). Until then P09-C04
  blocks Phase 09 (kind other).
- Resolved 2026-11-28 by the human ruling (error bound plus monotone decrease, amendment 19): tests/verification/
  sph/test_tvf_taylor_green.py 2 passed on main (d9fedc6) in 919 s loaded; errors 9.039e-2, 2.675e-2, 5.438e-3.

## P10-C01 (2026-11-29): pope2000_keps_decay UNVERIFIED (rule 1, kind reference)
- Pope 2000 sec. 10.4 and Launder-Spalding 1974 (C_e2) are closed: OpenAlex and Semantic Scholar closed,
  archive.org borrow-only, ScienceDirect 403. SymPy gives n = 1/(C_e2 - 1) = 25/23 at C_e2 = 1.92 (notes only).
- To unblock: a library read of C_e2 in a primary source.

## P10-C01 (2026-11-29): wilcox2006_komega UNVERIFIED (rule 1, Q1, kind reference)
- Wilcox 2008 doi:10.2514/1.36541 and the 2006 book are closed: OpenAlex and Semantic Scholar closed, AIAA 403, no
  archive.org item. The archived NASA TMR page is a pointer only under Q1. SymPy gives n = beta_star / beta_0 =
  75/59 (notes only).
- To unblock: a library read of beta_0 and beta_star.

## P7F-C03 (2026-12-01): ring added-mass check fails at beta 1000 (kind other)
- Commands run: step 14 R1 ring check (3 debug cycles, Phase 7F amendment 12), then the human-ruled re-run at the
  C03 Stokes numbers (amendment 14; ec221c9, 77e2657), bound formula unchanged.
- Outputs: beta 250: error 0.5524 / bound 0.6069 (D/h 16), 0.3829 / 0.4692 (D/h 32), pass. beta 1000: 0.4846 /
  0.4459 (D/h 16, fail), 0.2473 / 0.3082 (D/h 32). Without the inner-fluid term the error is 0.83 to 1.13, so the
  check discriminates. Spike S-AM and the C03 test (step 16) were not built, per the ruling.
- Hypotheses: the effective immersed-boundary wall sits about 1h out in oscillatory flow, beyond the h/2 of the
  steady Couette calibration; the Stokes layer is under-resolved at beta 1000 on D/h 16.
- Decision needed from human: accept C03 at beta 250 only, refine to D/h 32 and above for beta 1000, or keep C03
  blocked. Until then P7F-C03 blocks Phase 7F (kind other).
- Resolved 2026-12-02 by human ruling: C03 accepted at beta = 250; beta = 1000 kept as a `known_shortfall` case.

## P7F-C03 (2026-12-02, second block): spike S-AM fails criterion (3) (kind other)
- Commands run: spike S-AM at the pre-registered fallback (D/h = 24, 2 periods, 192 steps, b_geom 0.0341 at that h),
  beta 250 and 1000 (both needed for f_inf and b_visc); amendment 15 (e52612c). No debug cycles: amendment 12's three
  cycles already tested the effective-wall mechanism.
- Outputs: stable at both betas (2 to 6 IQN-ILS iterations); f(250)/f_0 0.92773, f(1000)/f_0 0.93773 (criterion 2
  passes); f_inf/f_0 0.94772, |f_inf/f_0 - 1| 0.0523 against b_geom + b_visc 0.0441 (criterion 3 fails); beta 250
  alone 0.0723, also outside. Effective added mass 1.25 m_a, consistent with the R1 ring (1.21).
- Decision needed from human: C03 cannot pass at beta 250 alone (its band needs the beta 1000 run). Options: withdraw
  C03 as a measured limitation (`gate.py --withdraw`), or keep it blocked. Until then P7F-C03 blocks Phase 7F.
- Resolved 2026-12-02: withdrawn as a measured limitation by human ruling (`gate.py --withdraw`).

## P7F-C07 (2026-12-05): Turek-Hron CSM and CFD parts outside their bands (kind other, section 16 H2)
- Commands run: tests/validation/fsi/test_turek_hron_parts.py at the S-TH fallback levels (D/h 16, 32; CSM 80x8)
  (672e2d0; amendment 15).
- Outputs: CSM1 ux -7.18032e-3 vs -7.18767e-3 +/- 1.4e-7, uy -66.0640e-3 vs -66.1023e-3 +/- 7e-7 (level steps shrink
  6.2e-5 then 2.1e-5); CFD1 drag 14.4264 vs 14.2929 +/- 5e-5, lift 1.27302 vs 1.11905 +/- 5e-6; CFD2 drag 135.956 vs
  136.700 +/- 5e-4, lift 14.7208 vs 10.5343 +/- 1.5e-4 (not converged between levels). CSM2 and CSM3 not measured:
  the dense Newton solve on 80x8 needs about 10 GB (machine 15.7 GB), CSM3 about 2000 such solves.
- Decision needed from human: withdraw C07 as a measured limitation of the immersed-boundary FSI at CPU-feasible
  resolution, or keep it blocked (finer grids and a Krylov structure solver would be needed).
- Resolved 2026-12-05: withdrawn as a CPU-resolution limitation by human ruling (`gate.py --withdraw`).

## P7F-C08 (2026-12-07): Turek-Hron FSI1 not CPU-feasible (withdrawn by human ruling)
- Commands run: tests/validation/fsi/test_turek_hron_fsi1.py at the S-TH fallback level (D/h 32), started 2026-12-03
  15:12 PST; stopped 2026-12-07 after about 4 days without completing (no output until exit, machine shared).
- Outputs: none; C07's CFD1 parts at the same level already miss their bands (P7F-C07 above).
- Human ruling 2026-12-05: C07 and C08 withdrawn as measured limitations at CPU resolution; the Turek-Hron bands need
  GPU-scale grids, queued with C09.
