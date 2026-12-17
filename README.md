# Silent Speech

Mouth a short sentence in English, check the predicted text, then play it through a local system voice. This experimental desktop app works phrase by phrase. It runs locally without a microphone or cloud API. You can teach it frequently used phrases and compare predictions on fresh attempts.

![Silent Speech training view with a practice sentence and the camera off](training.png)

The pretrained model is for research and non-commercial use only. See [implementation and terms](#implementation-and-terms).

## Run locally

Use desktop Chrome, Node.js 22 or newer, npm and curl. On macOS with Google Chrome installed, double-click **Start Silent Speech.command**. Or run the following from this folder.

```sh
npm ci
npm start
```

Open http://127.0.0.1:4178 in Chrome. First startup downloads about 213 MB of models and language data and checks SHA-256 hashes. Once dependencies and models are installed, you can run offline. Keep the terminal open and press Ctrl+C there to stop the server.

1. Click **Enable camera** and allow video access. Face the camera directly in even light, with only one person in frame.
2. Click **Start phrase** or press Space. Mouth a short sentence at a natural pace, for example “Can you open the window?” Pause briefly at each end. Click **Finish phrase** or press Space again. Capture ends automatically at 10 seconds.
3. Correct the transcript and choose an installed English voice. **Speak aloud** plays the edited text through your computer. Each processed clip replaces the previous transcript. Space types normally in the editor.
4. **Turn off** releases the camera and discards any unfinished capture. Close the tab when finished.

If the voice list is empty, install an English system voice and restart Chrome. If tracking drops, move closer, improve lighting and keep your entire face visible. Aim for 25–30 camera frames per second.

## Train on your own silent speech

1. Choose **Train**. Start with a few sentences and mouth each three times at a natural pace. Save a take only if you mouthed the prompt correctly, even if the displayed prediction was wrong. A progress bar tracks 108 takes across three stages of 12 sentences. You can stop at any time. Guided practice resumes at the first incomplete sentence.
2. Check the network status below the recording controls. A worker fits a personal neural network from retained examples on save, removal and reload. Older profiles still work for phrase matching. Only newly recorded takes contain the lip geometry needed for neural training.
3. Choose **Test** and try several fresh attempts. The last eight built-in prompts combine familiar words in new ways. The decoder never receives the expected sentence. Test attempts do not enter the training set.
4. In **Speak**, use **Other predictions** to choose an alternative when available. Edit the transcript and click **Learn this phrase** to add a corrected example. **Use original** restores the raw visual prediction. Keep a consistent camera angle and pause briefly at both ends of each take.

The profile holds up to 48 phrases with six recent takes each, subject to browser storage limits. In **My profile**, remove any mislabeled phrase and practice it again. Uncheck personalization to use only the visual model and English context ranking in Speak mode.

## Check accuracy

Test reports four predictions on the same video. **Original** is the raw greedy decode. **Context** adds beam search and English word-pair ranking. **Neural** also uses learned lip features. **Personal** adds the saved phrase matcher. Until training includes at least two distinct word pieces, Neural equals Context.

Lower word errors per 100 reference words is better. This measure counts substitutions, insertions and deletions, so extra words can push it above 100. Exact matches ignore punctuation and case. Scores reset after profile changes or reloads. Clips rejected for tracking or capture errors are excluded. Compare scores on several fresh attempts, including sentences you have never saved. Three takes is a practice goal, not a validated accuracy threshold.

## Limits and privacy

This is a research prototype. Visually similar sounds are ambiguous. The model was trained on videos of people talking, so mouthing silently may work less well. It can invent words or produce text from unrelated movement. Review every prediction. There is no automatic playback, continuous dictation or virtual microphone.

The Node server binds to loopback and serves only allowlisted files. The browser requests video only and the server disables microphone access via Permissions Policy. Frames and predictions are processed in tab memory without an upload or recording endpoint. Only explicitly saved labels and derived numerical patterns are stored in localStorage on this browser profile at http://127.0.0.1:4178. Treat those features as sensitive. They are not encrypted by the app. Clearing browser site data removes training. Use **My profile** to disable personalization for Speak, remove a sentence or delete the full profile. No video or audio is saved. Playback filters for voices the browser reports as local.

## Implementation and terms

The app uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) to measure both lip contours and the jaw relative to the eyes. It resamples the video to 25 fps and extracts normalized 88×88 grayscale mouth crops. A worker runs [quantized Auto-AVSR](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) in ONNX Runtime Web. Reference coordinates derive from [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., ICASSP 2023, Imperial College London (Apache 2.0).

A width-32 CTC prefix beam produces alternative transcriptions. A local bigram language model uses [Peter Norvig’s word-pair counts](https://norvig.com/ngrams/) derived from the Google Web Trillion Word Corpus. The language model can reorder close alternatives but cannot recover a sentence absent from the beam.

For an approved label, CTC Viterbi alignment estimates when each word piece occurred. The app stores five-frame windows of 24 lip and jaw measurements per aligned piece. A 32-hidden-unit neural classifier learns from these windows by backpropagation. It adds bounded adjustments to visual token scores before decoding. The large visual encoder stays frozen. Incorrect alignments, sparse examples and visually ambiguous words can hurt accuracy. The final phrase matcher uses dynamic time warping and can override the neural output on a close match.

**Research and non-commercial use only** under the linked checkpoint's LRS3 terms. Weights are downloaded separately and excluded from Git. Run `npm test` for the decoder, alignment, adaptation, geometry, sampling, scoring and profile tests. Synthetic tests check implementation behavior. They do not measure recognition accuracy on human silent speech.
