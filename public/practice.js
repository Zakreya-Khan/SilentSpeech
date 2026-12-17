import { tokenizer, align } from "./neural.js";
import {
  evaluation,
  edits,
  prompts,
  normalize,
  predict,
  train,
} from "./profile.js";
const $ = (id) => document.getElementById(id);
let trainer,
  encode,
  vocabulary,
  trainingClip = null;
export const isTest = () => mode === "test";
export function startTraining(worker, tokens) {
  trainer = worker;
  encode = tokenizer(tokens);
  vocabulary = tokens.length;
  rebuild();
}
function rebuild() {
  if (!trainer) return;
  const pairs = samples.flatMap((s) => s.sample.pairs || []);
  $("network").textContent = "Fitting personal network…";
  trainer.postMessage({ pairs });
}
function guided() {
  return prompts.find(
    (p) =>
      samples.filter(
        (s) => normalize(s.label) === normalize(p) && s.sample.pairs?.length,
      ).length < 3,
  );
}
$("resume").onclick = () => {
  const target = guided();
  if (target) {
    phrase.value = normalize(target);
    showPrompt();
  }
};
const key = "silent-speech.profile.v1";
const titles = {
  talk: "Speak silently.",
  train: "Train your profile.",
  test: "Test your progress.",
};
const intros = {
  talk: $("intro").textContent,
  train:
    "Mouth the sentence, then save a good take. Aim for three takes per phrase. You can also teach corrections in Speak.",
  test: "Compare original and personal predictions. Try the last eight prompts to test new combinations. Test takes are never saved.",
};
let snapshot = null;
let mode = "talk",
  samples = [],
  pending = null,
  locked = false,
  baseline = "",
  totals = Array(8).fill(0);
const phrase = $("phrase"),
  feedback = $("feedback");
function load() {
  try {
    const raw = localStorage.getItem(key);
    const saved = JSON.parse(raw || "[]");
    if (
      !Array.isArray(saved) ||
      saved.some((s) => !s?.label || s.sample?.seq?.length !== 16)
    )
      throw Error();
    samples = saved;
    snapshot = raw;
  } catch {
    alert("Cannot read your local training profile. Check browser storage.");
  }
}
function persist(next) {
  try {
    if (localStorage.getItem(key) !== snapshot) {
      load();
      render();
      alert("Your profile changed in another tab. Please record again.");
      return false;
    }
    const value = next.length ? JSON.stringify(next) : null;
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
    snapshot = value;
  } catch {
    alert("Could not save changes. Check available browser storage.");
    return false;
  }
  samples = next;
  rebuild();
  totals = Array(8).fill(0);
  render();
  return true;
}
function render() {
  const labels = new Map(prompts.map((label) => [normalize(label), label]));
  const counts = new Map();
  for (const { label } of samples) {
    const id = normalize(label);
    labels.set(id, label);
    counts.set(id, (counts.get(id) || 0) + 1);
  }
  $("summary").textContent =
    "My profile · " +
    counts.size +
    (counts.size === 1 ? " phrase · " : " phrases · ") +
    samples.length +
    (samples.length === 1 ? " saved take" : " saved takes");
  const current = phrase.value;
  if (mode === "test")
    for (const label of evaluation)
      if (!labels.has(normalize(label))) labels.set(normalize(label), label);
  phrase.replaceChildren(
    ...Array.from(labels, ([id, label]) => new Option(label, id)),
  );
  if (labels.has(current)) phrase.value = current;
  else if (mode === "test" && counts.size)
    phrase.value = counts.keys().next().value;
  $("list").replaceChildren();
  for (const [id, n] of counts) {
    const row = document.createElement("div"),
      del = document.createElement("button");
    row.className = "row";
    row.textContent = labels.get(id) + " · " + n + "/6";
    del.textContent = "Remove";
    del.onclick = () => {
      if (confirm("Delete all takes for “" + labels.get(id) + "”?"))
        persist(samples.filter((s) => normalize(s.label) !== id));
    };
    row.append(del);
    $("list").append(row);
  }
  $("reset").disabled = locked || !samples.length;
  showPrompt();
}
function showPrompt() {
  pending = null;
  trainingClip = null;
  $("choices").hidden = true;
  $("original").hidden = true;
  $("prompt").textContent = phrase.selectedOptions[0].text;
  const n = samples.filter((s) => normalize(s.label) === phrase.value).length;
  const learned = (id) =>
    samples.filter((s) => normalize(s.label) === id && s.sample.pairs?.length)
      .length;
  const done = prompts.reduce(
    (sum, p) => sum + Math.min(3, learned(normalize(p))),
    0,
  );
  const index = prompts.findIndex((p) => normalize(p) === phrase.value);
  $("progress").value = done;
  $("progress").hidden = mode === "test";
  $("stage").textContent =
    mode === "test"
      ? n
        ? "Practiced sentence"
        : "Unseen sentence"
      : (index < 0
          ? "Custom sentence"
          : ["1 · Everyday phrases", "2 · Longer phrases", "3 · Conversation"][
              Math.floor(index / 12)
            ]) +
        " · " +
        done +
        "/108";
  $("resume").hidden =
    mode !== "train" || !guided() || normalize(guided()) === phrase.value;
  $("count").textContent =
    mode === "test"
      ? n + " saved"
      : learned(phrase.value) + " neural takes · Goal 3";
  feedback.textContent =
    mode === "test"
      ? n
        ? "Ready for a fresh attempt."
        : "Try this sentence to check how well learning transfers."
      : n === 6
        ? "Saving again replaces the oldest of six takes."
        : "Record at your usual pace. A new recording replaces any unsaved take.";
  controls();
}
export function controls(capturing = locked) {
  const wasLocked = locked;
  locked = capturing;
  if (wasLocked && !locked) window.dispatchEvent(new Event("profile-idle"));
  for (const id of [
    "talk",
    "train",
    "test",
    "next",
    "phrase",
    "personal",
    "resume",
    "options",
  ])
    $(id).disabled = locked;
  for (const b of $("settings").querySelectorAll("button")) b.disabled = locked;
  $("reset").disabled = locked || !samples.length;
  $("save").disabled = locked || !pending;
  $("learn").disabled = locked || !pending || !$("words").value.trim();
}
export function discard() {
  pending = null;
  trainingClip = null;
  $("choices").hidden = true;
  $("original").hidden = true;
  controls();
}
export function receive({
  sample,
  text = "",
  error,
  alignment,
  candidates = [],
  context = "",
}) {
  trainingClip = alignment;
  pending = null;
  const decoded = candidates[0] || "";
  const prediction = error ? "" : predict(samples, sample, decoded);
  if (mode === "talk") {
    baseline = text;
    pending = sample;
    const result = $("personal").checked ? prediction : decoded;
    const choices = [...new Set([result, ...candidates, text].filter(Boolean))];
    $("choices").hidden = choices.length < 2 || !result;
    $("options").replaceChildren(
      new Option("Choose another prediction…", ""),
      ...choices.map((c) => new Option(c, c)),
    );
    $("options").onchange = () => {
      if ($("options").value) {
        $("words").value = $("options").value;
        $("words").dispatchEvent(new Event("input"));
      }
    };
    $("words").value = result;
    $("original").hidden = !text || result === text;
    return (
      error ||
      (!sample && result
        ? "Check the prediction. This take was too unclear to train."
        : result !== decoded
          ? "Personal match. Check the phrase before speaking."
          : result
            ? "Review the text. Edit it and choose Learn this phrase to save this take."
            : "No words detected. Try a short sentence.")
    );
  }
  if (error || (!sample && mode === "train")) {
    feedback.textContent =
      error || "No clear mouth movement detected. Try again in steady light.";
    return "Please repeat the sentence.";
  }
  if (mode === "train") {
    pending = sample;
    feedback.textContent =
      "Original prediction: " +
      (text || "No words") +
      "\nSave if you mouthed the prompt, even if the prediction was wrong.";
    return "Save this take or record again.";
  }
  const target = phrase.value;
  const [raw, wordCount] = edits(target, text);
  const [adapted] = edits(target, prediction);
  totals[6] += edits(target, context)[0];
  totals[7] += edits(target, decoded)[0];
  totals[3] += raw;
  totals[4] += adapted;
  totals[5] += wordCount;
  totals[0]++;
  totals[1] += Number(normalize(text) === target);
  totals[2] += Number(normalize(prediction) === target);
  feedback.textContent =
    "Original: " +
    (text || "—") +
    "\nContext: " +
    (context || "—") +
    "\nNeural: " +
    (decoded || "—") +
    "\nPersonal: " +
    (prediction || "—") +
    "\nExact matches this session · Original " +
    totals[1] +
    "/" +
    totals[0] +
    " · Personal " +
    totals[2] +
    "/" +
    totals[0] +
    "\nWord errors per 100 · Original " +
    Math.round((100 * totals[3]) / totals[5]) +
    " · Context " +
    Math.round((100 * totals[6]) / totals[5]) +
    " · Neural " +
    Math.round((100 * totals[7]) / totals[5]) +
    " · Personal " +
    Math.round((100 * totals[4]) / totals[5]);
  return normalize(prediction) === target
    ? "Personal prediction matched."
    : "The personal prediction missed this sentence.";
}
function save(label) {
  if (!pending) return;
  try {
    if (!trainingClip) throw Error("Please record another take.");
    const { logs, features } = trainingClip;
    const pairs = align(encode(label), logs, vocabulary, features);
    if (!pairs.length)
      throw Error(
        "Could not align the sentence. Try a longer take or shorter text.",
      );
    const advance =
      mode === "train" && normalize(guided() || "") === phrase.value;
    if (!persist(train(samples, label, { ...pending, pairs }))) return;
    if (advance && guided()) {
      phrase.value = normalize(guided());
      showPrompt();
    }
    $("hint").textContent =
      "Saved on this device. Try another take or choose a new sentence.";
    if (mode === "train")
      feedback.textContent = "Take saved. " + feedback.textContent;
  } catch (e) {
    $("hint").textContent = e.message;
  }
}
$("save").onclick = () => save($("prompt").textContent);
$("learn").onclick = () => save($("words").value.trim());
$("original").onclick = () => {
  $("words").value = baseline;
  $("words").dispatchEvent(new Event("input"));
  $("original").hidden = true;
};
$("reset").onclick = () => {
  if (confirm("Permanently delete all personal phrases and takes?"))
    persist([]);
};
$("next").onclick = () => {
  {
    phrase.selectedIndex = (phrase.selectedIndex + 1) % phrase.options.length;
  }
  showPrompt();
};
phrase.onchange = () => {
  showPrompt();
  phrase.blur();
};
for (const id of Object.keys(titles))
  $(id).onclick = () => {
    if (id === mode) return;
    speechSynthesis.cancel();
    mode = id;
    render();
    if (id === "train" && guided()) phrase.value = normalize(guided());
    for (const k of Object.keys(titles))
      $(k).setAttribute("aria-pressed", String(id === k));
    document.querySelector("h1").textContent = titles[id];
    $("intro").textContent = intros[id];
    $("practice").hidden = id === "talk";
    $("result").hidden = id !== "talk";
    $("modeLabel").textContent = id === "train" ? "Training" : "Fresh test";
    $("save").hidden = id === "test";
    if (
      id === "test" &&
      samples.length &&
      !samples.some((s) => normalize(s.label) === phrase.value)
    )
      phrase.value = normalize(samples[0].label);
    $("hint").textContent = document.querySelector("video").srcObject
      ? "Press Space to start and again to finish."
      : "Enable your camera to begin.";
    showPrompt();
  };
window.addEventListener("storage", (event) => {
  if (event.key === key || event.key === null) {
    load();
    rebuild();
    totals = Array(8).fill(0);
    if (!locked) render();
    else window.addEventListener("profile-idle", render, { once: true });
  }
});
load();
render();
