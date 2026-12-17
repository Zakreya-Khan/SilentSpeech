# Silent Speech

Mouth a short sentence in English, check the predicted text, then play it through a local system voice. This experimental desktop app works phrase by phrase. It needs no microphone, cloud API or personal training.

## Run locally

Use desktop Chrome, Node.js 22 or newer, npm and curl. On macOS with Google Chrome installed, double-click **Start Silent Speech.command**. Or run the following from this folder.

```sh
npm ci
npm start
```

Open http://127.0.0.1:4178 in Chrome. First startup downloads about 204 MB of models and checks SHA-256 hashes. Once dependencies and models are installed, you can run offline. Keep the terminal open and press Ctrl+C there to stop the server.

1. Click **Enable camera** and allow video access. Face the camera directly in even light, with only one person in frame.
2. Click **Start phrase** or press Space. Mouth a short sentence at a natural pace, for example “Can you open the window?” Pause briefly at each end. Click **Finish phrase** or press Space again. Capture ends automatically at 10 seconds.
3. Correct the transcript and choose an installed English voice. **Speak aloud** plays the edited text through your computer. Each processed clip replaces the previous transcript. Space types normally in the editor.
4. **Turn off** releases the camera and discards any unfinished capture. Close the tab when finished.

If the voice list is empty, install an English system voice and restart Chrome. If tracking drops, move closer, improve lighting and keep your entire face visible. Aim for 25–30 camera frames per second.

## Limits and privacy

This is a research prototype. Visually similar sounds are ambiguous. The model was trained on videos of people talking, so mouthing silently may work less well. It can invent words or produce text from unrelated movement. Review every prediction. There is no automatic playback, continuous dictation or virtual microphone.

The Node server binds to loopback and serves only allowlisted files. The browser requests video only and the server disables microphone access via Permissions Policy. Frames and predictions are processed in tab memory without an upload or recording endpoint. The application does not persist transcripts. Playback filters for voices the browser reports as local.

## Implementation and terms

Google [MediaPipe BlazeFace](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) locates eyes, nose and mouth. The app smooths keypoints, resamples to 25 fps and extracts normalized 88×88 grayscale mouth images. A worker runs [quantized Auto-AVSR](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) via ONNX Runtime Web and greedily decodes CTC tokens. Reference coordinates derive from [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., ICASSP 2023, Imperial College London (Apache 2.0).

**Research and non-commercial use only** under the linked checkpoint's LRS3 terms. Weights are downloaded separately and excluded from Git. Run `npm test` for the decoder, geometry, sampling and input validation tests.
