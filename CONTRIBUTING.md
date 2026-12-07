# Contributing to rshf

rshf is released on PyPI, so changes go through review on a branch first.

## Branches and releases

- Open pull requests against **`develop`**, not `main`.
- Keep each PR small: one model, or one fix.
- `main` only changes when a release is cut. That happens when `develop` is merged into `main` and a GitHub release is created. The release publishes to PyPI automatically (`.github/workflows/python-publish.yml`), so anything merged into `main` ships.
- **Don't break existing code.** People import `rshf.<model>.<Class>` and call `from_pretrained` with the IDs in the READMEs. If a change alters outputs or signatures, keep the old behaviour working or say so in the PR. Then the release notes can list it under "Upgrade notes".
- Bump the version in `setup.cfg` on `develop` when preparing a release. Use a minor bump for new models or behaviour changes and a patch bump for fixes only.

## Is the model in scope?

Read the [Scope](./README.md#scope) section first. In short, rshf loads pretrained **encoders that output embeddings**, mainly for geospatial data. It also includes a few general-purpose encoders that people use alongside them. Generative models, task-specific models (segmentation, detection, retrieval pipelines), training code and datasets don't belong here. If you're unsure, open an issue before writing code.

## Adding a model

Look at a recent addition as a template: `rshf/tte/` (location), `rshf/siglip2/` (image and text, wraps `transformers`) or `rshf/sat2sound/` (vendored code, several inputs).

1. **Package:** create `rshf/<name>/` with `__init__.py` and `model.py`.
   - Prefer `nn.Module` + `huggingface_hub.PyTorchModelHubMixin`, so `Model.from_pretrained("<org>/<repo>")` works.
   - If you copy code from the original repository, its licence must allow it. Put a header on each copied file naming the source repository, commit and licence. Copy the licence file into the folder.
2. **Registry:** add the architecture name to `_ARCHITECTURES` in `rshf/registry.py`, so `rshf.from_pretrained("<name>", "<checkpoint>")` works.
3. **Package data:** if the folder has non-Python files (`LICENSE`, `README.md`), list them under `[options.package_data]` in `setup.cfg`.
4. **Dependencies:** don't add a heavy dependency to `requirements.txt`. Do one of these instead:
   - reuse what rshf already has (`torch`, `timm`, `transformers`, `open_clip_torch`, `torchaudio`);
   - vendor the small part you need;
   - import the extra package inside the function that needs it, with an error message that says what to install.

   Never add a `git+https://` dependency: PyPI rejects packages that have one.
5. **Model page** `rshf/<name>/README.md`:
   - One paragraph saying what the model embeds, where the weights and code are, and their licences.
   - A `### Load` section with one `#### <Input>` heading per input the model takes, each followed by a single runnable ```` ```python ```` block. Use one of these headings: `Overhead image`, `Ground image`, `Location`, `Text`, `Audio`, or a name for the "Other" input (for example `Environment`).
   - Each example should run as-is: random or blank inputs, no files, and a final `print(emb.shape)  # torch.Size([...])` showing the output shape.
   - A `### Citation` section with the paper link and a BibTeX block.
6. **README table:** add a row to the right table in `README.md` ("Geospatial encoders" or "General-purpose encoders").
   - Each ✓ links to the matching example, for example `./rshf/<name>/README.md#overhead-image`.
   - Use (✓) for an input the paper's model has but rshf doesn't load yet.
   - Add a `<details>` BibTeX block under **Citing** and the same entry to `CITATIONS.bib`.
7. **Docs:** add the model to `docs/source/API.rst`, `docs/source/model_loading.rst` and `docs/source/citations.rst`.
8. **Tests:** add `tests/test_<name>.py`.
   - Tests must run **offline**: build the model from a config with random weights, or mock the download. CI has no network or GPU.
   - Check output shapes, that the registry entry works, and anything the wrapper computes itself (preprocessing, normalization).
9. **Check against the original:** before opening the PR, run the examples on real weights. Embeddings should match the original repository's code on the same inputs; say in the PR how closely they match.

   ```bash
   python scripts/run_readme_examples.py <name>
   ```

## Weights

- **Load from the original repository when one exists on the Hugging Face Hub**, instead of copying the weights to the MVRL organization.
- **Host a copy on `MVRL/` only when necessary:** for example, when the original weights are not on the Hub or need converting. The licence must allow redistribution.
  - The model card must set `license:`.
  - It must link to the original release, with "converted from <URL>".
  - It must include the citation.
- If the licence is unclear, don't upload; ask the authors first.
- **Lab models:** publish them on `MVRL/` with a licence and a model card. Prefer `config.json` + `model.safetensors` (what `PyTorchModelHubMixin` writes) over raw training checkpoints, which are larger and need `weights_only=False` to load.

## Gated models

Some weights require users to accept a licence on the Hugging Face Hub before downloading (for example Meta's DINOv3). For these:

- **Load from the gated original. Never re-host an ungated copy.** That would bypass the owner's licence terms.
- **Say it clearly:**
  - put "request access first" in the README table's "Other" column;
  - at the top of the model page, explain how to request access and log in (`hf auth login` or `HF_TOKEN`).
- **Catch the access error** (a gated, 401 or 403 error from the Hub) and raise a message naming the page where access is requested. See `rshf/dinov3/model.py`.
- **Don't test with real weights in CI.** `scripts/run_readme_examples.py` reports gated examples as "skipped (gated)" when the current login has no access.

## Running the tests

```bash
pip install -e .
cd tests && python -m unittest discover -s .
```
