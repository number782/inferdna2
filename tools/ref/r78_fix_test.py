import re
p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
start=s.index('    fn muse_snapshot_and_batch_smoke() {')
# include preceding #[test] #[ignore]? find start of test attrs: keep them, replace from fn to before next test marker
end=s.index('\n    #[test]\n    #[ignore]\n    fn microbench_iq3_batch()', start)
new='''    fn muse_snapshot_and_batch_smoke() {
        let path = std::env::var("INF_MUSE_SMOKE_MODEL").unwrap_or_else(|_| {
            r"S:\\qwen4\\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf".into()
        });
        // "The capital of France is" (BOS + 5 tokens).
        let prompt = [200000u32, 954, 7963, 320 + 3, 11698, 373];
        let maxdiff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        // Tiled chunked prefill (batch 64, one chunk) and post-hoc snapshots.
        let g1 = Gguf::open(&path).expect("open model");
        let mut a = MuseCpu::new(g1, 512).expect("MuseCpu");
        a.prefill(&prompt).expect("prefill");
        let la = a.logits().to_vec();
        let g2 = Gguf::open(&path).expect("open model");
        let mut b = MuseCpu::new(g2, 512).expect("MuseCpu");
        let snaps = b
            .prefill_with_snapshots(&prompt, &[2, 4])
            .expect("snapshot prefill");
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].0, 2);
        assert_eq!(snaps[1].0, 4);
        assert_eq!(&snaps[0].1[..4], b"MUSE");
        assert_eq!(
            u32::from_le_bytes(snaps[0].1[4..8].try_into().unwrap()),
            2
        );
        let maxl = maxdiff(&la, b.logits());
        assert!(maxl <= 2e-5, "logits diff after snapshot prefill {maxl}");
        // Restore the post-hoc pos-2 snapshot and prefill the suffix; the
        // result must match the full one-chunk prefill (suffix m=4 tiled).
        let g3 = Gguf::open(&path).expect("open model");
        let mut h = MuseCpu::new(g3, 512).expect("MuseCpu");
        h.restore_state(&snaps[0].1).expect("restore");
        h.prefill(&prompt[2..]).expect("suffix prefill");
        let maxh = maxdiff(&la, h.logits());
        assert!(maxh <= 2e-5, "logits diff after restore+prefill {maxh}");

        // Single-token path (no tiled GEMM): post-hoc snapshot bytes must be
        // identical to snapshotting the prefix alone, and restore+continue
        // must equal the full single-token prefill exactly.
        unsafe { std::env::set_var("INF_MUSE_BATCH", "1") };
        let g4 = Gguf::open(&path).expect("open model");
        let mut c = MuseCpu::new(g4, 512).expect("MuseCpu");
        let snaps1 = c
            .prefill_with_snapshots(&prompt, &[2, 4])
            .expect("single-token snapshot prefill");
        let g5 = Gguf::open(&path).expect("open model");
        let mut d = MuseCpu::new(g5, 512).expect("MuseCpu");
        d.prefill(&prompt[..2]).expect("prefix prefill");
        let direct = d.snapshot_state().expect("snapshot");
        assert_eq!(direct, snaps1[0].1, "post-hoc snapshot bytes differ");
        let g6 = Gguf::open(&path).expect("open model");
        let mut e = MuseCpu::new(g6, 512).expect("MuseCpu");
        e.restore_state(&snaps1[0].1).expect("restore");
        e.prefill(&prompt[2..]).expect("suffix prefill");
        let g7 = Gguf::open(&path).expect("open model");
        let mut f = MuseCpu::new(g7, 512).expect("MuseCpu");
        f.prefill(&prompt).expect("full single-token prefill");
        unsafe { std::env::remove_var("INF_MUSE_BATCH") };
        let maxe = maxdiff(e.logits(), f.logits());
        assert!(maxe <= 1e-6, "restore single-token logits diff {maxe}");
    }
'''
s=s[:start]+new+s[end:]
open(p,'w',encoding='utf-8',newline='').write(s)
print('replaced')
