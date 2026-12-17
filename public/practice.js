import { prompts, normalize, predict, train } from "./profile.js";
const $ = (id) => document.getElementById(id);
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
  test: "Mouth a trained sentence. Compare both predictions on this fresh take. Test attempts are never saved.",
};
let snapshot = null;
let mode = "talk",
  samples = [],
  pending = null,
  locked = false,
  baseline = "",
  totals = [0, 0, 0];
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
  totals = [0, 0, 0];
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
  $("original").hidden = true;
  $("prompt").textContent = phrase.selectedOptions[0].text;
  const n = samples.filter((s) => normalize(s.label) === phrase.value).length;
  $("count").textContent = n + " saved · " + (n >= 3 ? "Goal met" : "Goal 3");
  feedback.textContent =
    mode === "test"
      ? n
        ? "Ready for a fresh attempt."
        : "This sentence has no saved takes yet. Try Train first."
      : n === 6
        ? "Saving again replaces the oldest of six takes."
        : "Record at your usual pace. A new recording replaces any unsaved take.";
  controls();
}
export function controls(capturing = locked) {
  const wasLocked = locked;
  locked = capturing;
  if (wasLocked && !locked) window.dispatchEvent(new Event("profile-idle"));
  for (const id of ["talk", "train", "test", "next", "phrase", "personal"])
    $(id).disabled = locked;
  for (const b of $("settings").querySelectorAll("button")) b.disabled = locked;
  $("reset").disabled = locked || !samples.length;
  $("save").disabled = locked || !pending;
  $("learn").disabled = locked || !pending || !$("words").value.trim();
}
export function discard() {
  pending = null;
  $("original").hidden = true;
  controls();
}
export function receive({ sample, text = "", error }) {
  pending = null;
  const prediction = error ? "" : predict(samples, sample, text);
  if (mode === "talk") {
    baseline = text;
    pending = sample;
    const result = $("personal").checked ? prediction : text;
    $("words").value = result;
    $("original").hidden = !text || result === text;
    return (
      error ||
      (!sample && result
        ? "Check the prediction. This take was too unclear to train."
        : result !== text
          ? "Personal match. Check the phrase before speaking."
          : result
            ? "Review the text. Edit it and choose Learn this phrase to save this take."
            : "No words detected. Try a short sentence.")
    );
  }
  if (error || !sample) {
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
  totals[0]++;
  totals[1] += Number(normalize(text) === target);
  totals[2] += Number(normalize(prediction) === target);
  feedback.textContent =
    "Original: " +
    (text || "—") +
    "\nPersonal: " +
    (prediction || "—") +
    "\nExact matches this session · Original " +
    totals[1] +
    "/" +
    totals[0] +
    " · Personal " +
    totals[2] +
    "/" +
    totals[0];
  return normalize(prediction) === target
    ? "Personal prediction matched."
    : "The personal prediction missed this sentence.";
}
function save(label) {
  if (!pending) return;
  try {
    if (!persist(train(samples, label, pending))) return;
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
  for (let i = 0; i < phrase.options.length; i++) {
    phrase.selectedIndex = (phrase.selectedIndex + 1) % phrase.options.length;
    if (
      mode !== "test" ||
      !samples.length ||
      samples.some((s) => normalize(s.label) === phrase.value)
    )
      break;
  }
  showPrompt();
};
phrase.onchange = showPrompt;
for (const id of Object.keys(titles))
  $(id).onclick = () => {
    if (id === mode) return;
    speechSynthesis.cancel();
    mode = id;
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
    totals = [0, 0, 0];
    if (!locked) render();
    else window.addEventListener("profile-idle", render, { once: true });
  }
});
load();
render();
