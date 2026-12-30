KPL/MK

   dawn_vesta_grv221108_icq0512_v1.tm -- dawn_vesta_grv221108_v1.tm with DSK icq0512 instead
   of icq0256, nothing else changed (shape-resolution test, Dec 29 2026; the production set
   is still dawn_vesta_grv221108_v1.tm). Do not edit in place: a change of any kernel
   is a new file (_v2, ...) and a new registration-gate pilot.

   The Dawn gravity-team set grv221108 (naif.jpl.nasa.gov pub/naif/DAWN/kernels/), as in
   pole re-trace variant e (CLAUDE.md "Kernel test d/e"), plus the generic LSK, SCLK,
   planetary ephemeris and the FC IK. Nothing else: no folder scan (dawn_dynamic.tm is
   no longer used), no spacecraft CKs, no other Dawn or Vesta SPK, no other Vesta PCK.

   - pointing: DAWN_FC2 is a CK frame in dawn_v16.tf; its only CK is the grv221108 FC2 CK
     (one near-instant per image). No spacecraft CK is loaded, so there is no other
     pointing to fall back to: an image without an FC2 CK epoch cannot be traced.
   - orbit: dawn_grv_110723_120725_221108_v1.bsp (Dawn relative to Vesta);
     Vesta: sb_vesta_grv_221108.bsp; Sun and planets: de421.bsp.
   - Vesta frame IAU_VESTA: dawn_vesta_grv221108_v1.tpc (pole, PM, nutation, radii).
   - shape: dawn_vesta_grv_icq0512_v1.bds (SPC, built with that PCK; a known pair in
     geometry_engine.KNOWN_SHAPE_POLE_PAIRS, checked by sha256 at engine start).

   sha256 (DSK: Dec 29 2026, 112483328 bytes; the others: Dec 25 2026):
     dawn_vesta_grv_icq0512_v1.bds            cc48d28208a4b405687b8ee921749d9392d8c93da8d2eb6c19aa2226666c17d6
     dawn_vesta_grv221108_v1.tpc              bb17489f6d933124b502a3a9a5e3491a0d94ab34bb06a7addfa760bd8c681278
     dawn_fc2_110723_120725_grv221108_v1.bc   90106d194fe7e288cd03ecdf00aa2ae689d306403d019ee9e98b6a83008035b0
     dawn_v16.tf                              4a83f0228d232d055a6489c83433612185e6b33ee56d44b3e0f935e362575485

\begindata

   PATH_VALUES  = ( '/scratch/kaushim07/vesta_data/spice_kernels',
                    '/scratch/kaushim07/vesta_data/spice_kernels_grv221108' )
   PATH_SYMBOLS = ( 'SPICE', 'GRV' )

   KERNELS_TO_LOAD = (
      '$SPICE/naif0012.tls',
      '$SPICE/DAWN_203_SCLKSCET.00091.tsc',
      '$SPICE/de421.bsp',
      '$GRV/sb_vesta_grv_221108.bsp',
      '$GRV/dawn_grv_110723_120725_221108_v1.bsp',
      '$GRV/dawn_v16.tf',
      '$SPICE/dawn_fc_v02.ti',
      '$GRV/dawn_fc2_110723_120725_grv221108_v1.bc',
      '$GRV/dawn_vesta_grv221108_v1.tpc',
      '$GRV/dawn_vesta_grv_icq0512_v1.bds'
   )

\begintext
