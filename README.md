# OmegaRF quickstart: which device sent this radio burst? (WIDEFT)

## TL;DR

- **What:** hear one burst from a Bluetooth or WiFi device and say **which device sent it**, from 147 recorded
  devices. Then the harder version: **which unit of the same model** (three identical speakers, eight identical
  earbuds). Every burst's first 146 us is embedded by **OmegaRF 1.0** on the **Inference API**
  (`newton-omegarf:1.0-large`), and a small classifier on the embeddings answers. The model is never trained or
  fine-tuned: **one set of embeddings serves both questions**; only the small classifier changes.
- **The test is honest:** each device's last 9 bursts are the **test**, scored **once**. Every setting is chosen
  beforehand on its first 21, the **library**, and frozen. Two references get the same classifiers, tuned the same
  way, with no OmegaRF: the **classic hand-made input** (the burst's spectrum and its amplitude over time) and the
  burst's **level alone**.
- **Result (test, scored once):** OmegaRF names the device **79.8%** of the time (147 captures, chance 0.7%) and the
  unit of its model **89.2%** (chance 37%), against **64.5%** and **81.3%** for the hand-made input without OmegaRF,
  and 7.3% and 67.3% for level alone. OmegaRF is ahead with every number of training bursts per device, from 3 to 21.
  See [Results](#results).
- **Checked before it runs:** two read-only preflights, no API key needed: the data after extraction (Stage 1b) and
  every event against OmegaRF's rules before it is sent (Stage 2a). They caught two things you would otherwise
  measure wrongly; see [What the checks found](#what-the-checks-found).
- **One API call, no lifecycle:** `POST /api/inference/signals/embeddings`. No project, blueprint, package, deployment or
  upload.
- **Data:** [WIDEFT](https://doi.org/10.5281/zenodo.4116383) (New Mexico State University), CC BY 4.0: 100 bursts
  from each of 138 consumer devices, recorded in an anechoic chamber. **The prepared events are committed**
  (`data/prepared/`, 71 MB), so you can skip the 2 GB download and start at Stage 2a.

| Stage | What happens |
|---|---|
| 0a | **download** WIDEFT from Zenodo (2.05 GB zip), check its md5 |
| 0b | **extract** 30 bursts per capture from the zip, write SigMF |
| 1a | **look** at them: counts, bursts, units of one model |
| 1b | **data preflight**: counts, metadata, order, duplicates, clipping, lengths, signal |
| 1c | **prepare** every event's samples and its role (library or test) into `data/prepared/` (committed) |
| 2a | **event preflight**: every event against OmegaRF's rules, before any API call |
| 2b | **embed** 4,410 events with OmegaRF (one per burst, 146 us each) |
| 3a | **select** on the library: classifier and setting, by cross-validation; freeze them |
| 3b | **test**, once: the frozen settings on the test bursts, against two references |
| 3c | optional: figures, from burst to embedding, and how many bursts per device are needed |

## The scenario

- **A site wants to know which devices are transmitting.** Every Bluetooth and WiFi device announces itself with an
  address, but an address is easy to copy or randomise. The radio hardware is not: tiny manufacturing differences
  in a transmitter's oscillator, amplifier and filters shape every burst it sends, most visibly in the first
  microseconds after it switches on. That shape is the device's **RF fingerprint**.
- **Two questions, from the same burst:** **which device?** (147 recordings: is this a device we know, and which one)
  and **which unit of its model?** (the hard case: same make, same model, same firmware; only the hardware's
  imperfections differ).
- **Nothing about these devices is trained into OmegaRF.** It embeds one burst at a time. A few labelled bursts per
  device fit a small classifier on those embeddings, in seconds on a laptop. Enrolling a new device means recording
  a few of its bursts and refitting the small classifier, never a new model.
- **We report how it does on bursts it has never seen,** recorded later than the ones it learned from, against two
  references: the same classifier on the classic hand-made fingerprint input, and on signal level alone.

### The devices

WIDEFT recorded 138 devices (phones, laptops, tablets, earbuds, speakers, routers, clickers) of 79 models, 100
bursts each. Some devices were recorded more than once, in another radio mode, so there are 147 **captures**:

| Type | Captures | Band | Examples |
|---|---|---|---|
| Bluetooth | 81 | 2.4 GHz | AirPods, Beats, JBL and Bose speakers, laptops, phones |
| WiFi | 64 | 2.4 GHz (58), 5 GHz (6) | phones, laptops, tablets, routers; one router in 8 WiFi modes |
| Other | 2 | 908 / 916 MHz | two iClicker remotes |

**One capture is one class** for the `device` question: 147 classes, chance 0.7%. A router recorded in 802.11b and
in 802.11n is two classes: the question is "which device, in which mode".

For the `unit` question, 14 models were recorded with 2 to 8 units of the same make, model, band and protocol: 38
units. Stage 1a lists them; the largest is 8 AirPods earbuds (`Apple A2031/A2032`).

### The bursts, and how they are split

- **One event is one burst's switch-on:** 146 us starting just before the transmitter powers up. A Bluetooth burst
  lasts about 85 us after that, a WiFi burst about 1.1 ms, so the event holds all of a Bluetooth burst and the start
  of a WiFi one.
- **30 bursts per capture** are kept, evenly spaced over its 100 by burst number: 4,410 events.
- **Two roles, by time.** **library**: each capture's first 21 bursts by number. **test**: its last 9: 1,323 events.
  The roles are fixed in Stage 1c and written into `data/prepared/`. Burst numbers follow recording order (the
  corpus's README); some devices took several recording sessions to give 100 bursts, so a capture's later bursts can
  come from a later session.
- **Choosing (Stage 3a) uses the library only.** Its 21 bursts per capture are cut into 3 blocks of 7 consecutive
  bursts; each candidate is fitted on two blocks and scored on the third. So the choice, too, is scored on bursts
  recorded apart from its training ones. The best is frozen in `out/classify/settings.json`. The references are tuned
  the same way, on the same library.
- **Testing (Stage 3b) is once.** The frozen settings are fitted on the whole library and scored on the test.
  Nothing is chosen after seeing it.
- **No delivery role.** AURSAD-style quickstarts also keep a delivery role for batch agents run later; here the test
  is already the later bursts, and the Inference API has no batch run to rehearse.
- **What a split cannot remove:** each device was recorded once, in an anechoic chamber, about 5 cm from the antenna,
  in the orientation that gave the strongest signal. A deployment would hear devices at other distances, angles and
  rooms, which changes a burst more than the hardware does. This example shows what OmegaRF can tell apart in clean
  conditions; it is not a claim about a crowded room.

## New to RF data? Two minutes of background

- **A radio recording is a list of samples.** A receiver measures the signal at its antenna many times a second
  (here 56 million times: the *sample rate*, 56 MS/s).
- **Each sample is complex: two numbers, I and Q.** The receiver tunes to a *centre frequency* (here 2.437 or 2.442
  GHz for most devices) and records the band around it shifted down to 0 Hz. The two numbers per sample (in-phase
  and quadrature) keep track of whether a signal is above or below the centre: at 56 MS/s, a recording covers 28 MHz
  on each side. A Bluetooth channel is 1 MHz wide, a WiFi channel 20 MHz.
- **A burst** is one transmission: the transmitter switches on, sends a packet, switches off. WIDEFT stores each
  burst with 5,000 samples of background noise before it and after it, so every burst switches on at sample 5,000.
- **A spectrogram** shows a burst as an image: time across, frequency up, brightness = power. `prep/look.py` draws
  four: a Bluetooth burst is a thin bright line; a WiFi burst is a wide band.
- **Channels move.** Bluetooth hops between 79 channels from one packet to the next; a phone searching for WiFi
  networks sends on every channel in turn. So the same device's bursts land at different places in the recording.
- **SigMF** is the standard file format for recordings, two files each:
  - `<capture>.sigmf-data`: the raw samples, nothing else. Here `cf32_le`: pairs of 32-bit floats (I, Q),
    little-endian. `np.fromfile(path, dtype="<c8")` reads it.
  - `<capture>.sigmf-meta`: JSON saying how to read it (datatype, sample rate, centre frequency), what it is
    (device, model, unit), and where each burst starts and ends (`annotations`).
- **What OmegaRF takes:** one *event* is an array with **labelled axes**. Here each event is 4,096 complex samples
  with one TIME axis (its step: 1/28 MHz) and the centre frequency. The model reads them as physical quantities. It
  returns one 1,024-number vector (an *embedding*) per event.

### What an event keeps, and why

OmegaRF takes at most **8,192 complex samples per event**, and 4,096 embed about three times faster. From each burst,
Stage 1c:

1. **Cuts 8,192 samples** (146 us at 56 MS/s) from 512 samples before the switch-on: the switch-on, where
   fingerprints are strongest, with a little noise before it.
2. **Finds the burst's channel** (`embed.centre`): where its power is, rounded to the nearest MHz (the channel grid
   of both Bluetooth and WiFi), and shifts it to the middle.
3. **Keeps 28 MHz around it** (FFT, keep the middle 4,096 bins, inverse FFT): 4,096 samples at 28 MS/s, the same
   146 us. A WiFi channel (20 MHz) and a Bluetooth one (1 MHz) fit inside.

Rounding the shift to whole MHz keeps each transmitter's own small frequency error (tens of kHz) in the event: a
classic part of a fingerprint. The event is sent with the **receiver's** centre frequency, not the burst's channel:
a classifier should not name a device by the channels it happens to use. (Measured while building this example:
the channel and the level alone, with kNN, name the capture 33% of the time.)

## What the checks found

Two problems in the corpus would have changed the results without any error message. The preflights now catch both.

- **Repeated bursts (Stage 1b).** 40 burst files are byte-for-byte copies of another file of the same capture (the
  same burst saved under two numbers, e.g. MS-16K5's burst 1 and burst 74). A copy could sit in the library and its
  twin in the test, scored as a success. Stage 0b skips repeats before choosing bursts; Stage 1b checks that none
  remain.
- **Bursts outside the event (Stage 1b).** A first version kept the middle 28 MHz of every recording. But a Bluetooth
  device's channel is anywhere in the 56 MHz: for a Bluetooth burst, the middle 28 MHz held a median 11% of its power,
  so most events were noise, and a classifier scored on them would have measured each recording session's noise, not
  the device. Centring each burst on its channel keeps a median 97%. Stage 1b reports it as `burst inside its
  event's 28 MHz`.

The corpus also names its files `.sc16` (16-bit integers) though they hold 32-bit floats; Stage 0b reads them as
floats and checks every value is finite.

## Setup

```sh
git clone https://github.com/archetypeai/archetypeai-device-fingerprint-demo-inference-api.git
cd archetypeai-device-fingerprint-demo-inference-api

uv venv .venv && uv pip install -p .venv -r requirements.txt    # or: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate          # every command below assumes the venv is active
cp .env.example .env               # then fill in ATAI_API_KEY
```

- **A variable already exported in your shell wins over `.env`.** If Stage 2b answers `403 org_trial_expired` or `401`,
  check `env | grep ATAI`: a key meant for another deployment is set in the shell. `unset ATAI_API_KEY
  ATAI_API_ENDPOINT`, or run `env -u ATAI_API_KEY -u ATAI_API_ENDPOINT python ...`. Stage 2b prints the endpoint it uses
  first.
- **Only Stage 2b needs a key.** Everything else runs offline.
- **Free trial:** OmegaRF (`newton-omegarf:1.0-large`) is also served on the free trial. Use a free-trial key with
  `ATAI_API_ENDPOINT=https://try.archetypeai.app/api`. The free trial is performance-limited:
  measured at about 25 s per 8-event request, so Stage 2b takes much longer than on production.

**Shortcut:** the prepared events are committed in `data/prepared/`. To skip the download and Stages 0a-1c, start at
Stage 2a. Everything from Stage 2a on reads only `data/prepared/`; only Stage 1 needs the raw recordings.

## The stages

Every script runs from the repo root and is safe to rerun: Stages 0a and 0b keep what they already wrote, Stage 2b
keeps an embedding set it already made (`out/embed/bursts.npz`). Move `out/` aside to start again.

### Stage 0a: download

```sh
python prep/download.py                    # --connections 8
```

Downloads `WIDEFT.zip` (2.05 GB) from [Zenodo record 4116383](https://zenodo.org/records/4116383) into
`data/download/` and checks its md5. Zenodo serves one connection at about 0.5 MB/s, so the script fetches the file in
16 MB pieces over 8 connections at once.

**Expect:** a progress line every 256 MB, then `wrote data/download/WIDEFT.zip: md5 985702f80e97d5631bca519f56a0eec1 OK`.

### Stage 0b: extract

```sh
python prep/extract.py                     # --bursts 30
```

Reads `index.csv` and the burst files straight out of the zip, without unpacking it. For each capture, skips burst
files that repeat an earlier one, keeps `--bursts` of the rest evenly spaced by burst number, and writes
`data/raw/<capture>.sigmf-data` (the bursts one after another) and `.sigmf-meta` (labels, and where each burst
starts). Captures are numbered `c001`-`c147` in the index's order.

**Expect:** 15 lines `index path ... -> folder ...` (paths in `index.csv` spelled differently from the zip's folders,
e.g. `Harmon Kardon` for `Harman_Kardon`, matched to the closest unlisted folder), then `wrote 147 captures to
data/raw/ (0 already there): Bluetooth 81, Other 2, WiFi 64; 30 bursts each; skipped 40 repeated burst files`.
1.5 GB on disk.

### Stage 1a: look at the data

```sh
python prep/look.py
```

**Expect:** `147 captures of 138 devices; 30 bursts each; cf32_le at 56 MS/s`, the captures per type, band and
protocol, and the 14 models with several units. Draws:
- `out/inspect/bursts.png`: one burst each of a Bluetooth speaker, a 2.4 GHz WiFi device, a 5 GHz router and an
  iClicker: the whole burst as stored, with the time and the 28 MHz the event keeps marked, and the event itself.
  The Bluetooth burst sits 23 MHz from the recording's centre: the reason events are centred.
- `out/inspect/units.png`: three units of one model (Aimson Q88), 8 bursts each, switching on. Each unit repeats its
  own switch-on closely; the units differ only slightly. That difference is what the `unit` question asks for.

### Stage 1b: check the data

```sh
python prep/preflight_data.py
```

Read-only, on what Stage 0b wrote. FAIL stops you (non-zero exit); WARN is a property of the data worth knowing.
- **Structure:** captures per type and devices against the corpus's README (147: 81 Bluetooth, 64 WiFi, 2 other; 138
  devices); the same number of bursts in every capture; datatype, sample rate and centre frequency in every
  `.sigmf-meta`; bursts in recording order.
- **Samples:** finite, not clipped, no two bursts identical, every burst long enough for the event's window.
- **Signal:** each burst over its noise, measured in its strongest 1 MHz band (over all 56 MHz a 1 MHz Bluetooth burst
  barely raises the power); the share of each burst's power the event's 28 MHz keeps once centred.
- **For Stage 3:** models with several units; captures whose packets change partway (the corpus's notes).

**Expect:**

```
  PASS  captures per type                  147: Bluetooth 81, Other 2, WiFi 64, as in the corpus's README
  PASS  devices                            138 device ids; 9 captures are a device again in another radio mode
  ...
  PASS  no duplicate bursts                4410 bursts, all different (40 repeated files in the source skipped by Stage 0b)
  WARN  long enough for the window         1 shorter than 12,680 (c116: 11,664): its window starts earlier, from its last 8,192 samples
  ...
  WARN  bursts above their noise           18 bursts under 10 dB in 11 captures: c067 (3), c102 (3), c114 (3), c134 (2)
  PASS  burst inside its event's 28 MHz    after centring, the event keeps a median 97% of a burst's power; 13 bursts under half ...
  PASS  models with several units          14 models, 38 units (largest: Bluetooth Apple A2031/A2032 2.4GHz, 8)
  INFO  packets change within a capture    9 captures (index.csv notes, e.g. 'Bursts 1-15 Long; Bursts 15-100 Short'): ...
  10 PASS, 2 WARN, 0 FAIL, 2 INFO
```

The WARNs are real and are kept: one burst is too short for the usual window (its window starts a little earlier),
and 18 bursts are faint, which a deployment would meet too. The INFO about packets matters for the test: for 9
devices the corpus notes that later bursts carry two or three packets where earlier ones carried one, so their test
bursts look different from their library ones.

### Stage 1c: prepare the events

```sh
python prep/prepare.py
```

Computes, from `data/raw/`, the samples of every event Stage 2b will send (see
[What an event keeps](#what-an-event-keeps-and-why)), and writes them to `data/prepared/bursts.npz` as 16-bit
integer pairs with one scale per event (half the size of floats; the rounding is ~98 dB below the signal), with each
event's labels, level (log rms after the switch-on, for Stage 3's level-only reference) and **role**. Also writes
`manifest.json` (counts, roles, every capture's labels, sha256) and `NOTICE.md` (the attribution and every change made
to the data). This is the only stage after 0b that reads `data/raw/`.

**Expect:**

```
wrote data/prepared/bursts.npz: 4410 events from 147 captures, 4096 samples each, 71.4 MB; manifest.json, NOTICE.md
  library   3087 events: bursts 1-21 of each capture's 30
  test      1323 events: bursts 22-30 of each capture's 30
  14 models with 2+ units (the `unit` question): 38 units
```

### Stage 2a: check the events

```sh
python embed/preflight_events.py           # the same --batch as Stage 2b
```

Builds the events from `data/prepared/` with the same function Stage 2b uses, and checks, without calling the API,
what the Inference API would refuse or what would quietly mislead the model:
- **Refused by the API:** more than 8,192 samples an event, a dtype it doesn't take, bytes that don't match `shape` ×
  `dtype`, NaN or inf, more than 32 events or over 2 MiB a request.
- **Accepted, but wrong:** a TIME axis that isn't 1/sample rate (the model would read the wrong time scale), a
  missing centre frequency, 16-bit storage that loses the signal.
- **Roles:** every capture has bursts in both the library and the test.
- **INFO:** where the switch-on sits in each event, and how many requests Stage 2b will make.

**Expect:** `10 PASS, 0 WARN, 0 FAIL, 3 INFO`. `--batch 40` shows a FAIL (over 32 events a request) and a WARN (a
request that large has timed out).

### Stage 2b: embed

```sh
python embed/embed.py
```

- **Events:** one per burst, 4,410: `dtype` `cf32_le`, `shape` `[4096]`, one `TIME` axis (`unit` `s`, `scale`
  1/28 MHz = 35.7 ns), `labels.fc_hz` the receiver's centre frequency, `labels.bw_hz` 28 MHz.
- **Requests:** 8 events each, one at a time. A request has about a minute: 16 events took most of it, and two requests
  at once ran out of it (`504 query_timeout`).
- **Interruptions:** progress is saved after every request (`out/embed/bursts.partial.npy`). If the connection drops,
  the script waits and retries once a minute for up to an hour; if it stops anyway, run it again and it picks up
  where it stopped.

**Expect:** `147 captures -> 4410 events, 4096 complex samples at 28 MS/s (146 us each)`, a progress line every 320
events with the time to go, then `wrote out/embed/bursts.npz: (4410, 1024)`. Both roles are
embedded; labels and roles are never sent.

**Run again**, it keeps the embeddings in `out/embed/` (`kept out/embed/bursts.npz: already embedded, no API calls
made`) as long as they match `data/prepared/`; `--force` deletes them and embeds again. If a `--force` run stops
partway, run `python embed/embed.py` (without `--force`) to resume it.

### Stage 3a: select, on the library

```sh
python classify/classify.py select
```

- **Questions:** `device` (which of 147 captures; one classifier) and `unit` (which unit of its model; one small
  classifier per model with several units, 14 of them). The same embeddings answer both.
- **Candidates:** a **linear probe** (logistic regression, C 0.01, 0.1, 1, 10) or **kNN** (cosine, k 1, 5, 10).
- **Scoring:** library bursts only, 3-fold cross-validation over blocks of 7 consecutive bursts. The winner has the
  highest mean accuracy over the two questions.
- **References, chosen the same way:**
  - **baseline: spectrum + envelope:** the classic hand-made fingerprint input, from the very samples OmegaRF was
    sent: the log power spectrum in 512 bands of 55 kHz, and the amplitude over time in 512 steps of 0.29 us. 1,024
    numbers, like OmegaRF's embedding. OmegaRF has to add something to these to beat it.
  - **level only:** one number per burst, its log rms. In a chamber at a fixed distance, loudness alone says
    something about a device.
- **Writes** `out/classify/settings.json`: the frozen readouts, and every candidate's library score.

**Expect:**

```
select: library only (3087 bursts), 3-fold CV over blocks of 7 consecutive bursts
    OmegaRF                        linear probe C=0.01 device  63.0%  unit  79.1%
    ...
  OmegaRF: best linear probe C=1  device 75.6%  unit 82.7%
    ...
  baseline: spectrum + envelope: best kNN k=1  device 61.6%  unit 77.9%
    ...
  level only: best linear probe C=10  device 8.0%  unit 67.8%
chosen and frozen -> out/classify/settings.json
```

kNN is not tried on the level alone: cosine distance between single numbers is meaningless.

### Stage 3b: test, once

```sh
python classify/classify.py test
```

Fits the frozen settings on all 3,087 library bursts and scores the 1,323 test bursts, for OmegaRF and both
references, with chance for each question. Also prints `device` accuracy for Bluetooth and WiFi separately. Every
capture has 9 test bursts, so accuracy and balanced accuracy are the same. **Writes** `out/classify/test.json` and
`out/classify/test.png`: the test accuracies, the `unit` accuracy per model, and the embeddings of the 8 AirPods
earbuds in 2-D (t-SNE), test bursts circled.

**Expect:**

```
test: fitted on 3087 library bursts (each capture's first 21), scored once on 1323 test bursts (its last 9)
                                                          device      unit
  OmegaRF (linear probe C=1)                               79.8%     89.2%
  baseline: spectrum + envelope (kNN k=1)                  64.5%     81.3%
  level only (linear probe C=10)                            7.3%     67.3%
  chance                                                    0.7%     36.8%
  device, by type: Bluetooth OmegaRF 80.4% vs baseline 61.9%, WiFi OmegaRF 78.8% vs baseline 66.7%
```

### Stage 3c (optional): figures

```sh
python classify/explain.py
```

- `out/explain/1_burst_to_embedding.png`: one burst of a Bluetooth device, a WiFi device and an iClicker, followed
  through: the event's samples around the switch-on, its spectrum, and its 1,024-number embedding.
- `out/explain/2_bursts_needed.png`: `device` accuracy on the test when the classifier is fitted on only the first 3,
  7, 14 or all 21 library bursts per capture, with the readouts frozen by Stage 3a. It is a curve, not more test
  scores: nothing is chosen from it.

**Expect:**

```
device accuracy on the test, by library bursts per capture (frozen readouts):
  OmegaRF                          3: 45.7%   7: 62.7%  14: 75.0%  21: 79.8%
  baseline: spectrum + envelope    3: 34.8%   7: 46.9%  14: 56.2%  21: 64.5%
  level only                       3:  6.9%   7:  8.1%  14:  8.1%  21:  7.3%
```

## Results

December 2026, `newton-omegarf:1.0-large`, one event per burst, linear probe.

| | device (147) | unit (14 models) |
|---|---|---|
| **OmegaRF, test (scored once, 1,323 bursts)** | **79.8%** | **89.2%** |
| spectrum + envelope, no OmegaRF, test | 64.5% | 81.3% |
| level only, test | 7.3% | 67.3% |
| OmegaRF, library cross-validation (Stage 3a) | 75.6% | 82.7% |
| spectrum + envelope, library cross-validation | 61.6% | 77.9% |
| chance | 0.7% | 36.8% |

| Library bursts per device used to fit | 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| OmegaRF, `device`, test | 45.7% | 62.7% | 75.0% | 79.8% |
| spectrum + envelope, `device`, test | 34.8% | 46.9% | 56.2% | 64.5% |

C=1 and C=10 are within half a point in Stage 3a, so a rerun can pick C=10; the test then lands within about 2
points (one production run: 79.6% device, 87.4% unit).

Reading it:
- **Which device?** OmegaRF names one of 147 recordings from a single burst 4 times in 5, about 15 points ahead of
  the same classifiers on the hand-made input, on the test and on the library alike, and for Bluetooth (80.4% vs
  61.9%) and WiFi (78.8% vs 66.7%) alike.
- **Fewer examples:** with only 3 bursts per device OmegaRF gets 45.7%, the hand-made input 34.8%; the hand-made input
  needs all 21 bursts to reach what OmegaRF does with 7. Enrolling a device takes fewer recordings.
- **Which unit of the same model?** Harder than it looks: level alone gets 67% (two units of a model are often
  recorded at different loudness), so the room above chance is small. OmegaRF gets 89.2% against 81.3%, and is
  ahead or level on 10 of the 14 models: three Aimson Q88 speakers 100% against 74%, eight AirPods earbuds 94%
  against 82%. It is behind on four (the Dell PP32LB in both its radios, Beats, iClicker), each with 18 test bursts,
  where 2 bursts are 11 points.
- **Library and test agree:** OmegaRF's lead is 14 points on the library and 15 on the test for `device`; the
  test bursts were recorded later and are scored once.
- **What this does not show:** every device was recorded in one place, one orientation, 5 cm away. Part of what
  any classifier learns here is how each device sounded in that one session; a deployment needs bursts recorded
  across distances, angles and days to know how much of the fingerprint survives them.

## What OmegaRF takes, and how it differs from Omega

| | **Omega 1.5** (`omega-embedding`) | **OmegaRF 1.0** (`newton-omegarf:1.0-large`) |
|---|---|---|
| Route | `POST /api/inference/query` | `POST /api/inference/signals/embeddings` |
| Input | windows of real-valued sensor channels | `events[]`: one array each, real or complex, any number of **labelled axes** (TIME, FREQUENCY, CHANNEL, SPACE) |
| Context | none | units and steps of every axis, centre frequency, bandwidth, amplitude scale (dB, PSD), physical medium |
| Size | a window of 16 to 1,024 rows | up to **8,192 values** an event, all channels counted (2 per token, 4,096 tokens); more is refused unless `truncate: true` |
| Per request | — | up to 32 events, 2 MiB body |
| Output | 768 numbers per channel | **1,024 numbers per event**; `readout` `mean` (default), `attn_pool` or chosen layers of its 24 |

## Repo layout

| Path | What it is |
|---|---|
| `omegarf_api.py` | `.env` and the call, on the official [`archetypeai`](https://github.com/archetypeai/python-client) client: `iq_event()`, `embed()` with retries |
| `prep/download.py` | Stage 0a: the zip from Zenodo, in parallel ranges, md5-checked |
| `prep/extract.py` | Stage 0b: zip → SigMF, one recording per capture; index paths; repeated bursts |
| `prep/look.py` | Stage 1a: counts, bursts, units |
| `prep/preflight_data.py` | Stage 1b: the data checks |
| `prep/prepare.py` | Stage 1c: every event's samples, labels and role, from `data/raw/` to `data/prepared/` |
| `embed/embed.py` | the event (`centre`, `window`, `as_event`, `build_events`, shared by 1a-3); Stage 2b: embed, resumable |
| `embed/preflight_events.py` | Stage 2a: the event checks, against OmegaRF's rules |
| `report.py` | PASS / WARN / FAIL / INFO lines for the preflights |
| `classify/classify.py` | Stage 3a `select` (library, cross-validation, frozen settings) and 3b `test` (once), with the two references |
| `classify/explain.py` | Stage 3c: burst to embedding; bursts needed per device |
| `data/prepared/` | Stage 1c's output: `bursts.npz`, `manifest.json`, `NOTICE.md` (committed) |
| `data/download/`, `data/raw/`, `out/` | the download, the recordings, this run's outputs (not committed) |

## Licence

The code is licensed under the [Apache License 2.0](LICENSE). The data in `data/prepared/` is derived from WIDEFT and
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), like the corpus; see
[data/prepared/NOTICE.md](data/prepared/NOTICE.md) for the attribution and every change made. The raw recordings are
not redistributed: Stage 0a fetches them from their source.

## Data attribution

WIDEFT: A Corpus of Radio Frequency Signals for Wireless Device Fingerprint Research, by Abu Bucker Siddik, Dawson
Drake, Thomas Wilkinson, Phillip L. De Leon, Steven Sandoval and Margaret Campos (Physical Science Laboratory, New
Mexico State University), Zenodo, v1.0.0, 2020, [doi:10.5281/zenodo.4116383](https://doi.org/10.5281/zenodo.4116383),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The corpus's authors ask that it be cited as:
A. Bucker Siddik, D. Drake, T. Wilkinson, P. L. De Leon, S. Sandoval and M. Campos, "WIDEFT: A Corpus of Radio
Frequency Signals for Wireless Device Fingerprint Research," IEEE International Symposium on Technologies for Homeland
Security (HST), 2021.
