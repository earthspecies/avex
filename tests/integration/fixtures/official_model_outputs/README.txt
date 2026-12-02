Reference outputs of the official ESP models hosted on the Hugging Face Hub.

reference_outputs.npz holds one float32 array per official model: the model
output on a fixed synthetic batch (6 one-second sine clips at 16 kHz: 220, 440
and 880 Hz, amplitudes 0.8 and 0.9), mean-pooled to shape (6, D). Models are
loaded with load_model(name, device="cpu", return_features_only=True).

The corresponding test is
`tests/integration/test_official_models_output_regression.py`. It compares with
np.testing.assert_allclose (atol=1e-3, rtol=1e-3), so the values hold across
machines, thread counts and PyTorch versions: identical weights differ by about
1e-6, different weights by about 1 to 10.

Regenerate only when weights or preprocessing change on purpose:

    uv run python scripts/regenerate_official_model_reference_outputs.py

The script prints how far each model moved from the stored values; check that
before committing the new file.

Generated on 2026-12-02 with torch 2.11.0, Python 3.13.3, x86_64 Linux (AVX2), CPU.
