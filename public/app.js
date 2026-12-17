import { measure } from "./mesh.js";
import {
  startTraining,
  isTest,
  controls,
  discard,
  receive,
} from "./practice.js";
import { FaceLandmarker, FilesetResolver } from "./vision_bundle.mjs";
const $ = (id) => document.getElementById(id);
const video = document.querySelector("video"),
  power = $("power"),
  record = $("record"),
  hint = $("hint");
const words = $("words"),
  voice = $("voice"),
  speak = $("speak"),
  status = $("status");
const canvas = document.createElement("canvas"),
  ctx = canvas.getContext("2d", { willReadFrequently: true });
const trackingCanvas = document.createElement("canvas");
const tracker = trackingCanvas.getContext("2d", { willReadFrequently: true });
let detector,
  loaded = false,
  stream,
  tracking = false,
  frames = null,
  timer,
  busy = false,
  callback,
  start;
const worker = new Worker("./worker.js", { type: "module" });
function update() {
  power.disabled = !loaded || !detector;
  record.disabled = busy || (!tracking && !frames);
  if (!stream) status.textContent = power.disabled ? "Loading model…" : "Ready";
  else if (!frames)
    status.textContent = tracking
      ? "Face in view"
      : "Face forward and move closer";
  if (!stream && !power.disabled && !busy)
    hint.textContent = "Enable your camera to begin.";
}
function fatal(message) {
  console.error(message);
  hint.textContent =
    "Could not load the lip reader. Restart the app in Chrome.";
  status.textContent = "Unavailable";
}
worker.onerror = (e) => fatal(e.message);
worker.onmessage = ({ data }) => {
  if (data.fatal) return fatal(data.fatal);
  if (data.trained) {
    $("network").textContent = data.classes
      ? "Personal network ready · " +
        data.classes +
        " word pieces · " +
        data.count +
        " aligned examples"
      : "Save a sentence to train the personal network.";
    return;
  }
  if (data.ready) {
    startTraining(worker, data.tokens);
    loaded = true;
    update();
    return;
  }
  busy = false;
  update();
  hint.textContent = receive(data);
  controls(false);
  speechControls();
};
async function init() {
  detector = await FaceLandmarker.createFromOptions(
    await FilesetResolver.forVisionTasks("/wasm"),
    {
      baseOptions: { modelAssetPath: "/models/mesh.task" },
      runningMode: "VIDEO",
      numFaces: 2,
      minFaceDetectionConfidence: 0.6,
    },
  );
  update();
}
init().catch(fatal);
function scan(now) {
  if (!stream) return;
  const w = canvas.width,
    h = canvas.height;
  tracker.drawImage(video, 0, 0, trackingCanvas.width, trackingCanvas.height);
  const faces = detector.detectForVideo(trackingCanvas, now).faceLandmarks;
  const mesh = faces.length === 1 ? measure(faces[0], w, h) : null;
  tracking = !!mesh;
  if (frames) {
    status.textContent = tracking
      ? "● " + ((now - start) / 1000).toFixed(1) + " / 10 s"
      : "Face lost";
    if (tracking) {
      ctx.drawImage(video, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data,
        pixels = new Uint8Array(w * h);
      for (let i = 0; i < pixels.length; i++)
        pixels[i] =
          0.299 * rgba[4 * i] +
          0.587 * rgba[4 * i + 1] +
          0.114 * rgba[4 * i + 2];
      frames.push({ t: now, ...mesh, pixels });
    }
  }
  update();
  callback = video.requestVideoFrameCallback(scan);
}
function off() {
  clearTimeout(timer);
  frames = null;
  record.textContent = "Start phrase";
  video.cancelVideoFrameCallback(callback);
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  canvas.width = 0;
  trackingCanvas.width = 0;
  controls(busy);
  tracking = false;
  $("empty").hidden = false;
  power.textContent = "Enable camera";
  update();
}
power.onclick = async () => {
  if (stream) return off();
  power.disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30, max: 30 },
      },
    });
    stream.getVideoTracks()[0].onended = off;
    video.srcObject = stream;
    await video.play();
    canvas.width = Math.min(640, video.videoWidth);
    canvas.height = Math.round(
      (canvas.width * video.videoHeight) / video.videoWidth,
    );
    trackingCanvas.width = Math.min(352, canvas.width);
    trackingCanvas.height = Math.round(
      (canvas.height * trackingCanvas.width) / canvas.width,
    );
    $("empty").hidden = true;
    power.textContent = "Turn off";
    hint.textContent =
      "Press Space to start and again to finish. Keep your face centered.";
    callback = video.requestVideoFrameCallback(scan);
    update();
  } catch (e) {
    off();
    hint.textContent =
      "Camera unavailable. Check Chrome camera permissions and try again.";
  }
};
function finish() {
  clearTimeout(timer);
  record.textContent = "Start phrase";
  const clip = frames;
  frames = null;
  if (
    !clip?.length ||
    performance.now() - clip.at(-1).t > 300 ||
    clip[0].t - start > 300
  ) {
    controls(false);
    hint.textContent =
      "Keep your face in view for the whole phrase and try again.";
  } else {
    const fps = ((clip.length - 1) * 1000) / (clip.at(-1).t - clip[0].t);
    $("quality").textContent = Number.isFinite(fps)
      ? Math.round(fps) +
        " fps" +
        (fps < 22 ? " · Low frame rate. Try brighter light." : "")
      : "";
    busy = true;
    speechControls();
    hint.textContent = "Reading your lips…";
    worker.postMessage(
      {
        personal: isTest() || $("personal").checked,
        test: isTest(),
        frames: clip,
        w: canvas.width,
        h: canvas.height,
      },
      clip.map((f) => f.pixels.buffer),
    );
  }
  update();
}
record.onclick = () => {
  if (frames) return finish();
  speechSynthesis.cancel();
  discard();
  controls(true);
  frames = [];
  start = performance.now();
  timer = setTimeout(finish, 10000);
  record.textContent = "Finish phrase";
  hint.textContent =
    "Mouth your sentence now, then press Space or Finish phrase.";
};
document.addEventListener("keydown", (e) => {
  if (
    e.code === "Space" &&
    !e.repeat &&
    !["INPUT", "SUMMARY", "TEXTAREA", "SELECT", "BUTTON"].includes(
      e.target.tagName,
    )
  ) {
    e.preventDefault();
    record.click();
  }
});
for (const button of document.querySelectorAll("button"))
  button.addEventListener("click", () => button.blur());
window.addEventListener("pagehide", off);
let voices = [],
  playing = false;
function speechControls() {
  speak.disabled = !playing && (!words.value.trim() || !voices.length || busy);
  speak.textContent = playing ? "■   Stop playback" : "▶   Speak aloud";
  words.disabled = busy;
}
function listVoices() {
  const selected = voice.value;
  voices = speechSynthesis
    .getVoices()
    .filter((v) => v.localService && /^en/i.test(v.lang));
  voice.replaceChildren(
    ...voices.map((v) => new Option(v.name + " · " + v.lang, v.voiceURI)),
  );
  if (voices.some((v) => v.voiceURI === selected)) voice.value = selected;
  else if (!voices.length)
    voice.add(new Option("Install an English system voice"));
  else
    voice.selectedIndex = Math.max(
      0,
      voices.findIndex((v) => v.name === "Samantha"),
    );
  speechControls();
}
speechSynthesis.onvoiceschanged = listVoices;
listVoices();
words.oninput = () => {
  controls();
  speechControls();
};
$("clear").onclick = () => {
  speechSynthesis.cancel();
  discard();
  words.value = "";
  speechControls();
};
speak.onclick = () => {
  if (playing) {
    speechSynthesis.cancel();
    playing = false;
    speechControls();
    return;
  }
  const line = new SpeechSynthesisUtterance(words.value.trim());
  line.voice = voices[voice.selectedIndex];
  line.lang = line.voice.lang;
  line.onend = line.onerror = (e) => {
    playing = false;
    if (e.error && !["canceled", "interrupted"].includes(e.error))
      hint.textContent = "Playback failed. Try a different local voice.";
    speechControls();
  };
  playing = true;
  speechControls();
  speechSynthesis.speak(line);
};
