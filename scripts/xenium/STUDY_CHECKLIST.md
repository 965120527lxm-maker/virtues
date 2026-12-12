# Xenium–VirTues data structure study checklist

This checklist follows the new in-memory sample contract in
`virtues/data/xenium_samples.py`. It is written so it can be read offline after
cloning the repository.

## 1. Establish what the alignment coordinates mean

- [ ] Read `image_alignment.csv` as the H&E-to-Xenium transform saved by Xenium
      Explorer.
- [ ] Keep three coordinate quantities distinct:
      - reference Xenium image pixels (`xenium_origin_px`);
      - physical tile origin in micrometres (`origin_um`);
      - output tile resolution (`output_mpp_um`).
- [ ] Explain why a tile's pixel shape does not by itself specify its physical
      size. For example, 128 pixels at 1 µm/px covers 128 µm; 128 pixels at
      0.2125 µm/px covers 27.2 µm.

## 2. Read the sample classes

Open `virtues/data/xenium_samples.py` and follow this order:

1. `XeniumTileMetadata`: tissue/tile identity, Xenium pixel origin, physical
   origin, and image resolutions.
2. `TranscriptEvents`: sparse detections with local physical coordinates,
   feature names, gene flags, optional quality values, cell IDs, and mapped
   gene IDs.
3. `XeniumTileSample`: the paired H&E and Xenium image tensors, channel
   metadata, segmentation label maps, sparse transcript events, and tile
   metadata.
4. `XeniumTileBatch`: batched image and mask tensors plus one sparse transcript
   object and metadata record per tile.

Check the declared shapes:

- `he_image`: `[3, H, W]`
- `xenium_channels`: `[C, H, W]`
- `cell_instance_mask`, `nucleus_mask`: `[H, W]`
- `transcripts.xy_local_um`: `[N, 2]`, ordered as x then y
- `transcripts.feature_names`, `is_gene`, and optional per-event fields:
  length `N`

## 3. Understand batching

- [ ] Trace `collate_xenium_tiles()`: image tensors with fixed shapes are
      stacked along a batch dimension.
- [ ] Explain why transcripts remain a tuple of per-tile event lists: each tile
      can contain a different number of molecules, so there is no natural
      dense tensor shape without padding or spatial binning.
- [ ] Note the current rule: tiles in one batch must have the same image size,
      channel order, and UniProt mapping.

Expected batch shapes are `he_image [B, 3, H, W]`,
`xenium_channels [B, C, H, W]`, and one transcript object per batch item.

## 4. Connect it to the existing VirTues input

Read `virtues/data/virtues_dataset.py` and compare its return values with the
new sample:

- [ ] Existing VirTues pretraining consumes multiplex image channels, marker
      embedding indices, and a generated reconstruction mask.
- [ ] `to_virtues_multiplex()` selects channels with a valid marker index
      (`marker_indices >= 0`) and returns the image/marker pair for that path.
- [ ] The reconstruction mask is generated during pretraining. It is separate
      from the stored Xenium cell and nucleus label masks.
- [ ] H&E and transcripts are preserved in the sample, but the current
      VirTues pretraining model does not yet consume them.

## 5. Trace the source data into a sample

Use the pilot files under
`xe_human_kidney_data/prepared/pilot_tumor_immune_estimated/`:

- [ ] Inspect one tile NPZ: H&E, 35 Xenium channels, channel names, cell mask,
      and nucleus mask.
- [ ] Inspect `transcripts.parquet`: feature name, gene flag, coordinates,
      quality value, and cell ID.
- [ ] Explain how each transcript's global Xenium coordinates become
      tile-local micrometres.
- [ ] Explain how channel names map to UniProt IDs and then to VirTues marker
      embedding indices.

## 6. Know what remains to connect

The sample contract is in place. The next implementation steps are:

- [ ] Build a Dataset that enumerates all tile coordinates and reads each tile
      from the TIFF pyramids on demand using the alignment matrix.
- [ ] Apply the same spatial augmentation to H&E, Xenium channels, label masks,
      and transcript coordinates.
- [ ] Select the training resolution and image normalization. The current
      VirTues pretraining Dataset expects `128 × 128` image tiles.
- [ ] Add a transcript vocabulary and decide whether to keep molecule events
      sparse or aggregate them into spatial patches.
- [ ] Add model branches/fusion and objectives before claiming joint H&E,
      protein, and transcript training.

## Study checkpoint

Without opening the code, explain:

1. Which values identify a tile in the Xenium reference frame?
2. Why are transcript events kept separately for each tile in a batch?
3. Which fields can the current VirTues backbone use immediately?
4. What code still needs to change before H&E and transcript data affect model
   training?
