class TTSControls:

    # ---------- Sampling ----------
    temperature = 0.6
    top_k = 30
    top_p = 0.9
    repetition_penalty = 1.1

    # ---------- Speed ----------
    length_scale = 1.0

    # ---------- Text Handling ----------
    enable_batching = False
    max_text_chars = 300   # safer than tokens for now

    # ---------- Reference ----------
    use_reference_audio = True

    # ---------- Stitching ----------
    enable_crossfade = True
    fade_samples = 800

    # ---------- Debug ----------
    verbose = True
