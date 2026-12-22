// The practice page. It only shows things and sends the student's answers; the
// engine (the Python server) checks every answer, keeps mastery and picks problems.
// All text goes in with textContent, never as HTML, so no text can run as code.
"use strict";

// The tag that says why this problem came next, in the student's words (decided
// 2026-12-09). It heads the card shown before the problem.
const RULE_LABELS = {
  starting_check: "Starting check",
  follow_up: "Another go",
  stuck: "Building up to it",
  partway: "Keep going",
  review: "Keeping it fresh",
  new_skill: "New skill",
  relaxed: "More practice",
};
// Solid and stretch (PRD decision 12), said in plain words on the card itself.
const CHALLENGE_WORDS = {
  solid: "Within reach",
  stretch: "A stretch, worth it",
};
// The reason is said once, before the student sees the problem, as "You're doing this
// problem because ..." (decided 2026-12-10, from my mentor: one thing at a time). The
// engine's reasons start with a label ("Picked for you: ...") the tag already says, and
// a few are not "because" sentences, so the page turns them into one.
const REASON_LABEL = /^(Starting check|Picked for you|Review): /;
function becauseLine(reason) {
  let rest = reason.replace(REASON_LABEL, "").replace(/\.$/, "");
  rest = rest
    .replace(/^This problem starts you on (.+)$/, "it starts you on $1")
    .replace(/^More practice with (.+)$/, "you need more practice with $1")
    .replace(/^you'll practice (.+) again here, and this problem also works on (.+)$/, "it works on $2, and you'll practice $1 again too")
    .replace(/^You /, "you ");
  // "Because X, so Y" reads badly, so it becomes two sentences: the cause, then what
  // the problem does. Only a ", so" in the first sentence is the cause's end.
  const so = rest.indexOf(", so ");
  const stop = rest.indexOf(". ");
  if (so >= 0 && (stop < 0 || so < stop)) {
    const then = rest.slice(so + 5);
    return `You're doing this problem because ${rest.slice(0, so)}. ${then.charAt(0).toUpperCase()}${then.slice(1)}.`;
  }
  return `You're doing this problem because ${rest}.`;
}
// How a symbol in an expression step looks, and what to type for it.
const SYMBOL_LOOKS = { theta: "θ", mu: "μ", alpha: "α", beta: "β", omega: "ω", phi: "φ", lambda: "λ", v0: "v₀", x0: "x₀" };
// The math box (MathLive, a free open-source math editor like Desmos's; decided
// 2026-11-29): typing these words turns them into math. Only these, so "Fsinθ" never
// turns into an integral sign the way the editor's built-in list would.
const MATH_WORDS = {
  sqrt: "\\sqrt{#?}", cbrt: "\\sqrt[3]{#?}", sin: "\\sin", cos: "\\cos", tan: "\\tan",
  theta: "\\theta", mu: "\\mu", alpha: "\\alpha", beta: "\\beta", omega: "\\omega",
  phi: "\\phi", lambda: "\\lambda", pi: "\\pi",
};
// The buttons under the math box, after the step's own symbols: [label, LaTeX, name read aloud].
const MATH_KEYS = [
  ["a⁄b", "\\frac{#@}{#?}", "fraction"],
  ["x²", "#@^{2}", "squared"],
  ["xʸ", "#@^{#?}", "power"],
  ["√", "\\sqrt{#0}", "square root"],
  ["∛", "\\sqrt[3]{#0}", "cube root"],
  ["( )", "\\left(#0\\right)", "brackets"],
  ["×", "\\cdot", "times"],
  ["sin", "\\sin\\left(#0\\right)", "sine"],
  ["cos", "\\cos\\left(#0\\right)", "cosine"],
  ["tan", "\\tan\\left(#0\\right)", "tangent"],
];
const HAS_MATH_BOX = Boolean(window.MathfieldElement);
const FINE_POINTER = window.matchMedia("(pointer: fine)").matches;
if (HAS_MATH_BOX) {
  MathfieldElement.soundsDirectory = null; // no clicking sounds
  MathfieldElement.fontsDirectory = "/page/vendor/mathlive/fonts";
}
const SVG = "http://www.w3.org/2000/svg";
// The skills panel shows a level, not a raw number, so a new student does not read a
// column of low percentages as failing grades. ALMOST is the mastery number from which
// a skill shows as "Almost there"; "Mastered" comes from the engine's own rule.
const ALMOST = 0.6;

const state = {
  nickname: null,
  courseTitle: "",
  units: [], // [{title, lessons: [{id, title, skills, notes}]}] from the course file
  lesson: null, // the lesson open now: {id, title, skills, notes, unit}
  done: 0, // problems finished in this practice run, for "Problem 3" above a problem
  courseId: null,
  visit: 0, // counts screen changes; a reply that arrives after the student moved on is dropped
  loading: null, // the visit whose next problem is on its way, so a double click sends one request
  mastery: [], // [{id, name, mastery, mastered, tried}] in course order
  problem: null, // the problem being worked, as the server sent it
  pick: null, // the pick that led to it
  stepIndex: 0, // which step is being answered, counting from 0
  attempt: 1, // 1 or 2: only one more try after a miss
  hintShown: false,
  order: null, // the current order step's items as the student has arranged them
  busy: false, // true while an answer is on its way to the engine
  stepStarted: 0, // when the current try started, in milliseconds
  results: [], // per step: {firstTryRight, firstHint, firstGiven, outcome, shown}
  levelsBefore: {}, // skill name -> {level, mastery} when the problem started
  abilities: null, // [{id, name, means, mastery, first_tries, courses}], or null until loaded
};

// ---------- small helpers ----------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

const $ = (id) => document.getElementById(id);

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = new Error(`The server said ${response.status} for ${path}.`);
    error.status = response.status;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") error.detail = body.detail; // a plain message
    } catch (ignored) {
      // no readable message; the caller says something general
    }
    throw error;
  }
  return response.json();
}

// Show one view and move the keyboard to its heading, since the button just pressed is
// usually hidden by the change. A problem's own first input takes focus instead.
const VIEW_HEADINGS = { "home-view": "home-title", "library-view": "library-title", "lesson-view": "lesson-title", "summary-view": "summary-title", "done-view": "done-title" };

function show(view) {
  $("page-error").hidden = true;
  for (const id of ["home-view", "library-view", "lesson-view", "problem-view", "summary-view", "done-view"]) {
    $(id).hidden = id !== view;
  }
  // The home already lists every lesson, so the lesson list beside it would say it twice;
  // the library is about courses, not lessons.
  $("app").classList.toggle("at-home", view === "home-view" || view === "library-view");
  // While practicing on a phone the lesson list steps aside, so the problem comes first.
  $("app").classList.toggle("practicing", ["problem-view", "summary-view", "done-view"].includes(view));
  // The top bar marks where the student is: Home, Library, or Learn for a lesson and its practice.
  const place = { "home-view": "home", "library-view": "library" }[view] || "learn";
  for (const item of document.querySelectorAll(".nav-item")) {
    item.classList.toggle("active", item.dataset.place === place);
    item.setAttribute("aria-current", item.dataset.place === place ? "page" : "false");
  }
  window.scrollTo({ top: 0 });
  if (VIEW_HEADINGS[view]) $(VIEW_HEADINGS[view]).focus({ preventScroll: true });
}

function percent(value) {
  return `${Math.round(value * 100)}%`;
}

function answerText(value) {
  return Array.isArray(value) ? value.join(" → ") : String(value);
}

function levelOf(skill) {
  if (skill.mastered) return "Mastered";
  if (!skill.tried) return "Not started";
  return growingWord(skill.mastery);
}

// The word for a skill or ability that has been practiced but is not mastered.
function growingWord(mastery) {
  return mastery >= ALMOST ? "Almost there" : "Learning";
}

// ---------- start ----------

// The browser may refuse site storage; remembering is only a convenience.
function remember(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(`practice-${key}`);
    localStorage.setItem(`practice-${key}`, value);
  } catch (error) {
    return null;
  }
  return null;
}

function showError(message) {
  const box = $("page-error");
  box.textContent = message;
  box.hidden = false;
}

async function init() {
  // Listeners first, so pressing Start early never falls back to a plain form send.
  $("start-form").addEventListener("submit", onStart);
  $("start-practice").addEventListener("click", goPractice);
  $("next-problem").addEventListener("click", loadNextProblem);
  $("start-problem").addEventListener("click", openProblem);
  $("report-form").addEventListener("submit", onReport);
  $("report-skip").addEventListener("click", loadNextProblem);
  $("next-lesson").addEventListener("click", () => goLesson(nextLesson().id));
  $("summary-next-lesson").addEventListener("click", () => goLesson(nextLesson().id));
  // The browser's Back and Forward buttons move between the page's own screens.
  window.addEventListener("popstate", route);
  for (const item of document.querySelectorAll(".nav-item")) {
    item.addEventListener("click", () => {
      if (item.dataset.place === "home") goHome();
      else if (item.dataset.place === "library") go("#library");
      else if (!state.lesson) goLesson(firstLesson()); // Learn: the lesson I'm on
    });
  }
  // The skills panel is hidden until asked for, so the problem gets the room
  // (my 3.2 tryout, decided 2026-11-29). The lesson's own progress shows on the page.
  $("skills-toggle").addEventListener("click", () => setSkillsShown($("skills-panel").hidden));
  // Widening the window shows the full lesson list again.
  const wide = window.matchMedia("(min-width: 1001px)");
  wide.addEventListener("change", (event) => {
    if (event.matches) $("lesson-picker").open = true;
  });
  // On a wide screen the lesson list always shows, even if a key press tries to fold it.
  $("lesson-picker").addEventListener("toggle", () => {
    if (wide.matches && !$("lesson-picker").open) $("lesson-picker").open = true;
  });
  // On a touch screen the math box's own keyboard covers the bottom of the page; keep
  // room for it, so Check and the hint are never hidden under it.
  if (window.mathVirtualKeyboard) {
    mathVirtualKeyboard.addEventListener("geometrychange", () => {
      const height = Math.round(mathVirtualKeyboard.boundingRect.height);
      document.documentElement.style.setProperty("--keyboard", `${height}px`);
      const actions = document.querySelector(".step.current form > .actions:not([hidden])");
      if (height && actions) actions.scrollIntoView({ block: "nearest" });
    });
  }
  $("home-link").addEventListener("click", goHome);
  for (const button of document.querySelectorAll(".to-home")) button.addEventListener("click", goHome);
  for (const button of document.querySelectorAll(".back-to-lesson")) button.addEventListener("click", backToLesson);
  const saved = remember("nickname");
  if (saved) $("nickname").value = saved;
  try {
    const course = await api("/api/course");
    $("course-title").textContent = course.title;
    state.courseTitle = course.title;
    state.courseId = course.id;
    // A course with no units is practiced as one whole lesson.
    state.units = course.units.length ? course.units : [{
      title: course.title,
      lessons: [{ id: null, title: "Practice", skills: course.skills.map((s) => s.id), notes: [] }],
    }];
    $("start-button").disabled = false; // only now is there a lesson to open
  } catch (error) {
    $("course-title").textContent = "Could not reach the practice engine.";
    $("start-error").textContent = "Start the practice engine, then reload this page.";
  }
}

async function onStart(event) {
  event.preventDefault();
  const nickname = $("nickname").value.trim();
  $("start-error").textContent = "";
  let start;
  try {
    start = await api("/api/start", { nickname });
  } catch (error) {
    $("start-error").textContent = error.status === 422
      ? "That nickname did not work. Use 1 to 24 letters, digits, spaces, _ or -."
      : "Could not reach the practice engine. Is it running?";
    return;
  }
  state.nickname = start.nickname;
  remember("nickname", nickname);
  $("welcome").hidden = true;
  $("app").hidden = false;
  const who = $("who");
  who.hidden = false;
  $("skills-toggle").hidden = false;
  $("topnav").hidden = false;
  who.replaceChildren(
    `${nickname} · `,
    el("button", { class: "btn quiet", type: "button", text: "Change nickname", onclick: changeNickname }),
  );
  state.mastery = start.mastery;
  route(); // the screen in the address, so a reload comes back to the same place
}

// A new nickname starts from the course home, not where the last student was.
function changeNickname() {
  history.replaceState(null, "", location.pathname);
  location.reload();
}

// ---------- where the student is (the address bar) ----------

// Each screen has its own address (#home, #library, #lesson/3_2_work, #practice/3_2_work),
// so the browser's Back and Forward buttons and reloading go where the student expects.
// A course with no units has one lesson with no id; its address word is "all".
function lessonWord(lessonId) {
  return lessonId === null ? "all" : lessonId;
}

function go(address, { replace = false, from = null } = {}) {
  if (location.hash !== address) history[replace ? "replaceState" : "pushState"]({ from }, "", address);
  route();
}

function goHome() {
  go("#home");
}

function goLesson(lessonId) {
  go(`#lesson/${lessonWord(lessonId)}`);
}

function goPractice() {
  go(`#practice/${lessonWord(state.lesson.id)}`, { from: location.hash });
}

// From practice back to its lesson. If the lesson is the screen before this one, step
// back to it, so Back afterwards doesn't land in the practice again.
function backToLesson() {
  const address = `#lesson/${lessonWord(state.lesson.id)}`;
  if (history.state?.from === address) history.back();
  else go(address, { replace: true });
}

function route() {
  if (!state.nickname) return; // the nickname screen comes first
  const [place, word] = location.hash.slice(1).split("/");
  let lesson = null;
  try {
    if (word !== undefined) lesson = allLessons().find((l) => lessonWord(l.id) === decodeURIComponent(word));
  } catch (error) {
    lesson = null; // a broken address, like "%E0", goes home like any unknown one
  }
  if (place === "library") return showLibrary();
  if (place === "lesson" && lesson) return openLesson(lesson.id);
  if (place === "practice" && lesson) {
    const practicing = ["problem-view", "summary-view", "done-view"].some((id) => !$(id).hidden);
    if (practicing && state.lesson?.id === lesson.id) return; // already there
    openLesson(lesson.id);
    startPractice();
    return;
  }
  if (location.hash !== "#home") history.replaceState(null, "", "#home"); // an unknown address
  showHome();
}

// ---------- lessons ----------

function allLessons() {
  return state.units.flatMap((unit) => unit.lessons.map((lesson) => ({ ...lesson, unit: unit.title })));
}

// The saved lesson belongs to one student and one course.
function lessonKey() {
  return `lesson:${state.courseId}:${state.nickname}`;
}

// The lesson to open: the one this student last opened, unless they have mastered it, or
// else the first, in course order, with a skill they can start now (not mastered, and
// everything it builds on known).
function firstLesson() {
  const lessons = allLessons();
  const saved = lessons.find((lesson) => lesson.id === remember(lessonKey()));
  if (saved && !lessonDone(saved)) return saved.id;
  const startable = new Set(state.mastery.filter((s) => !s.mastered && s.ready).map((s) => s.id));
  const open = lessons.find((lesson) => lesson.skills.some((id) => startable.has(id)));
  return (open || lessons[0]).id;
}

function nextLesson() {
  const lessons = allLessons();
  const index = lessons.findIndex((lesson) => lesson.id === state.lesson.id);
  return lessons[index + 1] || null;
}

function lessonDone(lesson) {
  const mastered = new Set(state.mastery.filter((s) => s.mastered).map((s) => s.id));
  return lesson.skills.length > 0 && lesson.skills.every((id) => mastered.has(id));
}

// Where a student is in a lesson: "done" when every skill is mastered, "started" once
// any of its skills has been tried, else "new".
function lessonStatus(lesson) {
  if (lessonDone(lesson)) return "done";
  const tried = new Set(state.mastery.filter((s) => s.tried).map((s) => s.id));
  return lesson.skills.some((id) => tried.has(id)) ? "started" : "new";
}

const STATUS_WORDS = { new: "Not started", started: "In progress", done: "Done ✓" };

// One small bar per skill of the lesson, filled as far as its mastery, and empty until
// the skill is tried (a new student's starting estimate is not progress). Spans, not
// divs, so the bars can sit inside a button.
// A skill's name as a label on its own: with a capital first letter. Names are
// written to read inside sentences ("you mastered work done by a force"), so they may
// start lowercase (decided 2026-12-14).
function asLabel(name) {
  return name ? name[0].toUpperCase() + name.slice(1) : name;
}

function skillBars(lesson) {
  const skills = state.mastery.filter((s) => lesson.skills.includes(s.id));
  return el(
    "span",
    { class: "progress-bars", "aria-hidden": "true" },
    ...skills.map((s) => {
      const fill = el("span");
      fill.style.width = s.mastered ? "100%" : s.tried ? percent(s.mastery) : "0%";
      return el("span", { class: `bar${s.mastered ? " full" : ""}`, title: asLabel(s.name) }, fill);
    }),
  );
}

// "1 of 3 skills mastered"
function skillsMastered(lesson) {
  const mastered = new Set(state.mastery.filter((s) => s.mastered).map((s) => s.id));
  const count = lesson.skills.filter((id) => mastered.has(id)).length;
  return `${count} of ${lesson.skills.length} skill${lesson.skills.length === 1 ? "" : "s"} mastered`;
}

// ---------- course home ----------

function showHome() {
  state.lesson = null;
  state.problem = null; // an answer still on its way must not reopen the problem here
  state.visit += 1;
  renderMastery(state.mastery);
  renderHome();
  show("home-view");
  loadAbilities(state.visit); // not waited for: the home and Continue show at once
}

function renderHome() {
  const lessons = allLessons();
  const done = lessons.filter(lessonDone).length;
  $("home-title").textContent = state.courseTitle;
  $("home-summary").textContent =
    `${done} of ${lessons.length} lesson${lessons.length === 1 ? "" : "s"} done. ` +
    "A lesson is done when all of its skills are mastered.";
  // The lesson to go on with: the same one the page would open by itself.
  const next = lessons.find((lesson) => lesson.id === firstLesson());
  const allDone = done === lessons.length;
  // "Continue" once the student has opened this lesson before or practiced its skills.
  // (A course with no units has one lesson with no id, which is never saved.)
  const opened = next.id !== null && remember(lessonKey()) === next.id;
  const fresh = lessonStatus(next) === "new" && !opened;
  $("continue-card").replaceChildren(
    el(
      "div",
      { class: "card continue-card" },
      el(
        "div",
        {},
        el("p", { class: "eyebrow", text: allDone ? "Every lesson done" : fresh ? "Start here" : "Continue where you left off" }),
        el("h2", { text: next.title }),
        el("p", { class: "small muted", text: `${next.unit} · ${skillsMastered(next)}` }),
      ),
      el("button", {
        class: "btn primary",
        type: "button",
        text: allDone ? "Review it →" : fresh ? "Start →" : "Continue →",
        onclick: () => goLesson(next.id),
      }),
    ),
  );
  $("home-units").replaceChildren(
    ...state.units.map((unit) =>
      el(
        "section",
        { class: "card home-unit" },
        el("h2", { text: unit.title }),
        el(
          "ul",
          { class: "home-lessons" },
          ...unit.lessons.map((lesson) => {
            const status = lessonStatus(lesson);
            return el(
              "li",
              {},
              el(
                "button",
                { type: "button", class: `home-lesson ${status}`, onclick: () => goLesson(lesson.id) },
                el(
                  "span",
                  { class: "home-lesson-text" },
                  el("span", { class: "home-lesson-title", text: lesson.title }),
                  el("span", {
                    class: "small muted",
                    text: skillsMastered(lesson),
                  }),
                ),
                skillBars(lesson),
                el("span", { class: `chip status-${status}`, text: STATUS_WORDS[status] }),
              ),
            );
          }),
        ),
      ),
    ),
  );
  renderAbilities();
}

// ---------- abilities that go with you (T11e) ----------

// The student's abilities from every course, asked for each time the home opens. If the
// request fails, the section stays as it was (hidden at first) and the home works on.
async function loadAbilities(visit) {
  let reply;
  try {
    reply = await api("/api/abilities", { nickname: state.nickname });
  } catch (error) {
    return;
  }
  if (!stillHere(visit)) return; // the student left the home meanwhile
  state.abilities = reply.abilities;
  if (!$("home-view").hidden) renderAbilities();
}

// "AP US History" from "AP US History: Period 3, 1754–1800", so the line stays short.
function shortTitle(title) {
  return title.split(":")[0].trim();
}

// "A", "A and B", "A, B and C"
function joinTitles(titles) {
  if (titles.length < 2) return titles.join("");
  return `${titles.slice(0, -1).join(", ")} and ${titles[titles.length - 1]}`;
}

function renderAbilities() {
  const box = $("home-abilities");
  if (!state.abilities) {
    box.hidden = true;
    return;
  }
  const heading = el("h2", { id: "abilities-heading", text: "Abilities that go with you" });
  if (!state.abilities.length) {
    box.replaceChildren(
      heading,
      el("p", { class: "small muted", text: "Abilities show up here as you practice them. They go with you to every course." }),
    );
    box.hidden = false;
    return;
  }
  // Abilities have no streak rule, so they never show "Mastered", only the word a
  // practiced skill gets (a draft for Jonathon to check, 2026-12-21).
  const row = (ability) => {
    const fill = el("span");
    fill.style.width = percent(ability.mastery);
    return el(
      "li",
      { class: "skill-row" },
      el(
        "div",
        { class: "skill-top" },
        el("span", { class: "skill-name", title: ability.means, text: asLabel(ability.name) }),
        el("span", { class: "skill-level", text: growingWord(ability.mastery) }),
      ),
      el("div", { class: "bar", "aria-hidden": "true" }, fill),
      el("p", {
        class: "small muted ability-where",
        title: ability.courses.join(" · "),
        // Two courses can shorten to the same words, so each is named once.
        text: `Practiced in ${joinTitles([...new Set(ability.courses.map(shortTitle))])}`,
      }),
    );
  };
  box.replaceChildren(heading, el("ul", { class: "mastery" }, ...state.abilities.map(row)));
  box.hidden = false;
}

function renderLessonNav() {
  $("lesson-nav").replaceChildren(
    ...state.units.map((unit) =>
      el(
        "div",
        { class: "lesson-unit-block" },
        el("p", { class: "lesson-unit", text: unit.title }),
        el(
          "ul",
          { class: "lesson-list" },
          ...unit.lessons.map((lesson) =>
            el(
              "li",
              {},
              el(
                "button",
                {
                  type: "button",
                  class: lesson.id === state.lesson?.id ? "lesson-link current" : "lesson-link",
                  "aria-current": lesson.id === state.lesson?.id ? "page" : null,
                  onclick: () => goLesson(lesson.id),
                },
                lesson.title,
                lessonDone(lesson) ? el("span", { class: "lesson-check", "aria-hidden": "true", text: " ✓" }) : null,
                lessonDone(lesson) ? el("span", { class: "visually-hidden", text: " (all skills mastered)" }) : null,
              ),
            ),
          ),
        ),
      ),
    ),
  );
}

// ---------- library ----------

function showLibrary() {
  state.lesson = null;
  state.problem = null; // an answer still on its way must not reopen the problem here
  state.visit += 1;
  renderMastery(state.mastery);
  const lessons = allLessons();
  const done = lessons.filter(lessonDone).length;
  $("library-courses").replaceChildren(
    el(
      "div",
      { class: "card continue-card" },
      el(
        "div",
        {},
        el("h2", { text: state.courseTitle }),
        el("p", { class: "small muted", text: `${done} of ${lessons.length} lesson${lessons.length === 1 ? "" : "s"} done` }),
      ),
      el("button", { class: "btn primary", type: "button", text: "Open course →", onclick: goHome }),
    ),
  );
  show("library-view");
}

function openLesson(lessonId) {
  state.lesson = allLessons().find((lesson) => lesson.id === lessonId);
  state.problem = null; // an answer still on its way must not reopen the problem here
  state.visit += 1;
  if (lessonId !== null) remember(lessonKey(), lessonId);
  $("lesson-unit").textContent = state.lesson.unit;
  $("lesson-title").textContent = state.lesson.title;
  $("lesson-notes").replaceChildren(...state.lesson.notes.map((note) => el("li", { text: note })));
  $("lesson-notes").hidden = !state.lesson.notes.length;
  renderLessonNav();
  $("lesson-picker-current").textContent = ` · ${state.lesson.title}`;
  // On a narrow screen the lesson list folds away once a lesson is chosen.
  $("lesson-picker").open = window.matchMedia("(min-width: 1001px)").matches;
  renderMastery(state.mastery);
  show("lesson-view");
}

function startPractice() {
  state.done = 0;
  loadNextProblem();
}

// ---------- skills panel ----------

function setSkillsShown(shown) {
  $("skills-panel").hidden = !shown;
  $("app").classList.toggle("skills-hidden", !shown);
  $("skills-toggle").textContent = shown ? "Hide my skills" : "Show my skills";
  $("skills-toggle").setAttribute("aria-expanded", String(shown));
  if (shown) {
    $("skills-heading").scrollIntoView({ block: "nearest" });
    $("skills-heading").focus({ preventScroll: true });
  }
}

// How far this lesson's practice has come: one bar per lesson skill, and how many
// are mastered. All mastered means the lesson's practice is finished.
function renderProgress() {
  if (!state.lesson) return;
  const skills = state.mastery.filter((s) => state.lesson.skills.includes(s.id));
  const done = skills.filter((s) => s.mastered).length;
  const finished = skills.length > 0 && done === skills.length;
  for (const slot of document.querySelectorAll(".progress-slot")) {
    slot.replaceChildren(
      el(
        "div",
        { class: `lesson-progress${finished ? " finished" : ""}` },
        el("span", {
          class: "small",
          text: finished
            ? `Lesson practice finished ✓ ${skills.length === 1 ? "Its skill is" : `All ${skills.length} skills are`} mastered.`
            : `Lesson practice: ${done} of ${skills.length} skill${skills.length === 1 ? "" : "s"} mastered`,
        }),
        skillBars(state.lesson),
      ),
    );
  }
}

function renderMastery(mastery, activeName = null) {
  state.mastery = mastery;
  const inLesson = new Set(state.lesson ? state.lesson.skills : []);
  const row = (skill) => {
      const level = levelOf(skill);
      const classes = ["skill-row"];
      if (skill.mastered) classes.push("mastered");
      if (skill.name === activeName) classes.push("active");
      const bar = el("span");
      bar.style.width = percent(skill.mastery);
      return el(
        "li",
        { class: classes.join(" ") },
        el(
          "div",
          { class: "skill-top" },
          el("span", { class: "skill-name", text: asLabel(skill.name) }),
          el("span", { class: "skill-level", text: skill.mastered ? "Mastered ✓" : level }),
        ),
        el("div", { class: "bar", "aria-hidden": "true" }, bar),
      );
  };
  $("mastery-lesson").replaceChildren(...mastery.filter((s) => inLesson.has(s.id)).map(row));
  $("mastery").replaceChildren(...mastery.filter((s) => !inLesson.has(s.id)).map(row));
  if (state.lesson) renderLessonNav(); // a lesson's ✓ can change after any answer
  if (!$("home-view").hidden) renderHome();
  renderProgress();
}

// ---------- the next problem ----------

async function loadNextProblem() {
  const visit = state.visit;
  if (state.loading === visit) return; // a double click must not ask twice
  state.loading = visit;
  try {
    await fetchNextProblem(visit);
  } finally {
    if (state.loading === visit) state.loading = null; // only once the problem is open (or failed)
  }
}

// True while the student is still on the screen that asked (they may have gone back,
// home, or to another lesson meanwhile).
function stillHere(visit) {
  return state.visit === visit;
}

async function fetchNextProblem(visit) {
  const lessonId = state.lesson.id;
  let next;
  try {
    next = await api("/api/lesson/next", { nickname: state.nickname, lesson_id: lessonId });
  } catch (error) {
    if (stillHere(visit)) showError("Could not get your next problem. Try again in a moment.");
    return;
  }
  if (!stillHere(visit)) return; // the student went elsewhere meanwhile
  if (!next.pick) {
    const did = state.done ? `You did ${state.done} problem${state.done === 1 ? "" : "s"}. ` : "";
    $("done-line").textContent = next.writing
      ? `${did}A new problem for you is being written and checked. Try again in a minute or two.`
      : `${did}Come back tomorrow for new ones, or try another lesson.`;
    $("next-lesson").hidden = !nextLesson();
    show("done-view");
    return;
  }
  await startProblem(next.pick, visit);
}

// Why this problem comes first, on its own card; the problem stays hidden until the
// student presses Start, so the two are never on screen together (decided 2026-12-10).
function ruleLabel(pick) {
  return RULE_LABELS[pick.rule] || pick.rule;
}

function pickTags(pick) {
  return el(
    "div",
    { class: "pick-tags" },
    el("span", { class: `chip ${pick.challenge}`, text: CHALLENGE_WORDS[pick.challenge] }),
    state.lesson.skills.includes(pick.skill_id)
      ? null
      : el("span", { class: "chip", text: "From another lesson" }),
    // Written by the AI for this course and passed every check (T7g).
    pick.generated ? el("span", { class: "chip", text: "New problem" }) : null,
  );
}

function missedBox(pick) {
  if (!pick.missed) return null;
  return el(
    "p",
    { class: "missed-box" },
    el("strong", { text: `The step you missed, in “${pick.missed.problem_title}”: ` }),
    `step ${pick.missed.step_position} asked `,
    el("q", { text: pick.missed.step_prompt }),
  );
}

// ---------- working a problem ----------

async function startProblem(pick, visit) {
  let problem;
  try {
    problem = await api(`/api/problems/${encodeURIComponent(pick.problem_id)}`);
  } catch (error) {
    if (stillHere(visit)) showError("Could not open that problem. Try again in a moment.");
    return;
  }
  if (!stillHere(visit)) return; // the student went elsewhere meanwhile
  state.problem = problem;
  $("page-error").hidden = true;
  state.pick = pick;
  state.stepIndex = 0;
  state.results = [];
  state.levelsBefore = Object.fromEntries(
    state.mastery.map((s) => [s.name, { level: levelOf(s), mastery: s.mastery }]),
  );
  $("practice-count").textContent = `${state.lesson.title} · problem ${state.done + 1}`;
  $("problem-title").textContent = state.problem.title;
  // How long the problem is, not "Easy" or "Hard": a label for everyone could
  // contradict the stretch tag, which is about this student (decided 2026-12-09).
  const count = state.problem.steps.length;
  $("problem-size").textContent = `${count} step${count === 1 ? "" : "s"}`;
  $("problem-prompt").textContent = state.problem.prompt;
  renderSource(state.problem.source);
  renderPicture(state.problem.picture);
  renderGraph(state.problem.graph);
  resetReport();
  $("why-tag").textContent = ruleLabel(pick);
  $("why-line").textContent = becauseLine(pick.reason);
  $("why-extra").replaceChildren(...[missedBox(pick), pickTags(pick)].filter(Boolean)); // no missed step: no box
  $("why-card").hidden = false;
  $("problem-card").hidden = true;
  show("problem-view");
  $("why-line").focus({ preventScroll: true }); // a screen reader reads the reason first
}

// Start: the reason steps aside and the problem takes its place. The first step's clock
// starts here, so time spent reading the reason does not count as time on the step.
function openProblem() {
  if (!state.problem || !$("problem-card").hidden) return; // a second click does nothing
  $("why-card").hidden = true;
  $("problem-card").hidden = false;
  startStep();
  // The problem starts at its title, so a screen reader reads the scenario before the
  // first question; Tab then goes to the first answer.
  $("problem-title").focus({ preventScroll: true });
}

// A real source the problem is built around, word for word, with who made it, when,
// and the archive it was copied from (PRD decision 18).
function renderSource(source) {
  const box = $("problem-source");
  box.hidden = !source;
  if (!source) return;
  $("source-text").replaceChildren(
    ...source.text.split(/\n\s*\n/).map((part) => el("p", { text: part.trim() })),
  );
  $("source-text").setAttribute("cite", source.url);
  const link = el("a", { href: source.url, target: "_blank", rel: "noopener noreferrer", text: source.credit });
  $("source-credit").replaceChildren(
    el("span", { class: "source-who", text: `${source.author}, ${source.title} (${source.date})` }),
    document.createTextNode(" · Source: "),
    link,
  );
}

// A real picture the problem is built around, from the copy saved with the course, with
// who made it, when, its licence and a link to its page on Wikimedia Commons. The old
// picture goes first, so the last problem's picture never shows while this one loads.
function renderPicture(picture) {
  const box = $("problem-picture");
  const img = $("picture-img");
  img.removeAttribute("src");
  $("picture-credit").replaceChildren();
  box.hidden = !picture;
  if (!picture) return;
  // The width and height hold its place, so the problem does not jump once it loads.
  img.width = picture.width;
  img.height = picture.height;
  img.alt = picture.alt;
  $("picture-description").textContent = picture.description || "";
  img.src = picture.src;
  $("picture-open").href = picture.src;
  const who = picture.date ? `${picture.author} (${picture.date})` : picture.author;
  const link = (href, text) => el("a", { href, target: "_blank", rel: "noopener noreferrer", text });
  const dot = "\u00a0· "; // the dot stays on the line before it, never alone on a line
  $("picture-credit").replaceChildren(
    el("span", { class: "picture-title", text: picture.title }),
    document.createTextNode(`${dot}${who}${dot}`),
    link(picture.licence_url, picture.licence),
    document.createTextNode(dot),
    link(picture.url, picture.credit),
  );
}

// A line graph from the problem's points, such as force against position. Drawn as
// SVG shapes made one by one, never from text, like the rest of the page.
function renderGraph(graph) {
  const box = $("problem-graph");
  box.hidden = !graph;
  if (!graph) {
    box.replaceChildren();
    return;
  }
  const W = 420, H = 240, left = 52, right = 16, top = 16, bottom = 44;
  const xs = graph.points.map((p) => p[0]);
  const ys = graph.points.map((p) => p[1]);
  const xMin = Math.min(0, ...xs);
  const xMax = Math.max(0, ...xs) > xMin ? Math.max(0, ...xs) : xMin + 1;
  const yMin = Math.min(0, ...ys);
  const yMax = Math.max(0, ...ys) > yMin ? Math.max(0, ...ys) : yMin + 1;
  const sx = (x) => left + ((x - xMin) / (xMax - xMin)) * (W - left - right);
  const sy = (y) => top + ((yMax - y) / (yMax - yMin)) * (H - top - bottom);
  const make = (tag, attrs, text) => {
    const node = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const label = (v) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : String(+v.toFixed(2)));
  const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "graph-svg", "aria-labelledby": "graph-title" });
  const description = graph.points.map((p) => `(${label(p[0])}, ${label(p[1])})`).join(", ");
  svg.append(make("title", { id: "graph-title" }, `${graph.y_label} against ${graph.x_label}: straight lines through ${description}`));
  // Gridlines at even steps (so areas can be counted), plus every point's own value.
  const niceStep = (span) => [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((s) => span / s <= 6) || span / 5;
  const ticks = (low, high, own) => {
    const step = niceStep(high - low);
    const even = [];
    for (let v = Math.ceil(low / step) * step; v <= high + 1e-9; v += step) even.push(+v.toFixed(6));
    const mine = own.map((v) => +v.toFixed(6));
    // An even tick too close to a point's own value would print on top of it.
    const clear = even.filter((v) => mine.every((m) => m === v || Math.abs(m - v) >= step * 0.4));
    return [...new Set([...clear, ...mine])].sort((a, b) => a - b);
  };
  const xTicks = ticks(xMin, xMax, xs);
  const yTicks = ticks(yMin, yMax, [0, ...ys]);
  for (const x of xTicks) {
    svg.append(make("line", { x1: sx(x), y1: top, x2: sx(x), y2: H - bottom, class: "grid" }));
    svg.append(make("text", { x: sx(x), y: H - bottom + 16, "text-anchor": "middle", class: "tick" }, label(x)));
  }
  for (const y of yTicks) {
    svg.append(make("line", { x1: left, y1: sy(y), x2: W - right, y2: sy(y), class: "grid" }));
    svg.append(make("text", { x: left - 6, y: sy(y) + 4, "text-anchor": "end", class: "tick" }, label(y)));
  }
  svg.append(make("line", { x1: left, y1: sy(0), x2: W - right, y2: sy(0), class: "axis" }));
  svg.append(make("line", { x1: sx(0), y1: top, x2: sx(0), y2: H - bottom, class: "axis" }));
  svg.append(make("polyline", { points: graph.points.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" "), class: "plot" }));
  svg.append(make("text", { x: (left + W - right) / 2, y: H - 8, "text-anchor": "middle", class: "axis-label" }, graph.x_label));
  svg.append(make("text", { x: 14, y: (top + H - bottom) / 2, "text-anchor": "middle", class: "axis-label", transform: `rotate(-90 14 ${(top + H - bottom) / 2})` }, graph.y_label));
  box.replaceChildren(svg);
}

function startStep() {
  state.attempt = 1;
  state.order = null; // a new step starts from its own shuffled items
  state.hintShown = false;
  state.stepStarted = performance.now();
  renderSteps();
}

function renderSteps() {
  const steps = state.problem.steps;
  // Finished steps the student opened stay open when the steps are drawn again.
  const opened = [...$("steps").querySelectorAll(".step.done details")].map((d) => d.open);
  const items = [];
  for (let i = 0; i <= state.stepIndex && i < steps.length; i++) {
    items.push(i < state.stepIndex ? doneStep(steps[i], state.results[i]) : currentStep(steps[i]));
  }
  $("steps").replaceChildren(...items);
  $("steps").querySelectorAll(".step.done details").forEach((d, i) => {
    d.open = Boolean(opened[i]);
  });
  const current = steps[state.stepIndex];
  renderMastery(state.mastery, current ? current.skill_name : null);
  const focus = $("steps").querySelector(".step.current input:not([disabled]), .step.current math-field, .step.current .order-item button:not([disabled])");
  // A choice step keeps the keyboard on its first option; a typed answer on its box.
  if (focus) focus.focus({ preventScroll: true });
  // A new step scrolls into sight (on a phone it would start below the screen).
  const shown = $("steps").querySelector(".step.current");
  if (shown && state.stepIndex > 0 && state.attempt === 1) shown.scrollIntoView({ block: "nearest" });
}

function stepHead(step, mark) {
  return el(
    "div",
    { class: "step-head" },
    el("span", { class: "step-num", text: `Step ${step.position} of ${state.problem.steps.length}` }),
    el("span", { class: "step-skill", text: asLabel(step.skill_name) }),
    mark,
  );
}

// A finished step folds into two short lines (its mark and its answer), so the problem's
// numbers stay close to the step being worked. Tapping it opens the question and the why.
function doneStep(step, result) {
  let mark;
  if (result.outcome === "first") {
    const text = result.firstHint ? "✓ Right first try, with hint" : "✓ Right first try";
    mark = el("span", { class: "step-mark right", text });
  } else if (result.outcome === "second") {
    mark = el("span", { class: "step-mark", text: "Right on 2nd try" });
  } else {
    mark = el("span", { class: "step-mark wrong", text: "Answer shown" });
  }
  let answer;
  if (result.shownLatex) {
    const math = mathView(result.shownLatex);
    math.tabIndex = -1; // the fold itself takes the click and the keyboard
    // A screen reader can't read the drawn formula inside the fold, so it gets the
    // formula in words instead ("the square root of ...").
    math.setAttribute("aria-hidden", "true");
    const spoken = el("span", { class: "visually-hidden", text: spokenMath(result.shownLatex) });
    answer = el("span", { class: "step-given" }, "Answer: ", math, spoken);
  } else {
    answer = el("span", { class: "step-given", text: `Answer: ${answerText(result.shown)}` });
  }
  return el(
    "li",
    { class: "step done" },
    el(
      "details",
      {},
      el(
        "summary",
        { class: "step-summary" },
        el("span", { class: "step-num", text: `Step ${step.position} of ${state.problem.steps.length}` }),
        mark,
        answer,
      ),
      el("p", { class: "step-skill", text: asLabel(step.skill_name) }),
      el("p", { class: "step-prompt", text: step.prompt }),
      result.explanation ? el("p", { class: "step-why", text: `Why: ${result.explanation}` }) : null,
    ),
  );
}

function currentStep(step) {
  const form = el("form", { class: "step-form", onsubmit: (event) => onCheck(event, step) });
  const hintBox = el("p", { class: "hint", tabindex: "-1", hidden: !state.hintShown, text: `Hint: ${step.hint}` });
  const actions = el(
    "div",
    { class: "actions" },
    el("button", { class: "btn primary", type: "submit", text: "Check" }),
    state.hintShown ? null : el("button", {
      class: "btn",
      type: "button",
      text: "Show hint",
      onclick: (event) => {
        state.hintShown = true;
        hintBox.hidden = false;
        event.currentTarget.remove();
        hintBox.focus(); // the button is gone, so keep the keyboard on the hint
      },
    }),
  );
  // Answer, then what went wrong, then the hint, then the buttons.
  const slot = el("div", { class: "feedback-slot", id: `feedback-${step.position}`, role: "status", "aria-live": "polite" });
  form.append(answerInput(step), slot, hintBox, actions);
  const control = form.querySelector("fieldset, math-field, input[type=text]");
  if (control) {
    const described = [control.getAttribute("aria-describedby"), slot.id].filter(Boolean).join(" ");
    control.setAttribute("aria-describedby", described);
  }
  return el(
    "li",
    { class: "step current" },
    stepHead(step, state.attempt === 2 ? el("span", { class: "step-mark", text: "One more try" }) : null),
    el("p", { class: "step-prompt", id: `prompt-${step.position}`, text: step.prompt }),
    form,
  );
}

function answerInput(step) {
  if (step.kind === "choice") {
    const name = `step-${step.position}`;
    return el(
      "fieldset",
      { class: "options" },
      el("legend", { class: "visually-hidden", text: step.prompt }),
      ...step.options.map((option) => {
        const tried = state.attempt === 2 && option === state.results[state.stepIndex]?.firstGiven;
        return el(
          "label",
          { class: "option" },
          el("input", { type: "radio", name, value: option, disabled: tried }),
          el("span", { text: tried ? `${option} (your first try)` : option }),
        );
      }),
    );
  }
  if (step.kind === "expression") {
    return HAS_MATH_BOX ? mathInput(step) : textFormulaInput(step);
  }
  if (step.kind === "number") {
    return el(
      "div",
      { class: "number-row" },
      el("input", {
        type: "text",
        inputmode: "decimal",
        name: "number",
        "aria-labelledby": `prompt-${step.position}`,
        "aria-describedby": `number-note-${step.position}`,
        placeholder: "a number",
        autocomplete: "off",
      }),
      // How to round, only where the answer need not match exactly (checking.py says).
      el("span", {
        class: "small muted",
        id: `number-note-${step.position}`,
        text: ["Just the number, no units.", step.rounding].filter(Boolean).join(" "),
      }),
    );
  }
  // An order step: move items up and down until they are in order.
  const list = el("ol", { class: "order-list", "aria-labelledby": `prompt-${step.position}` });
  const order = state.order && state.order.position === step.position ? state.order.items : [...step.items];
  state.order = { position: step.position, items: order };
  const move = (from, to, direction) => {
    [order[from], order[to]] = [order[to], order[from]];
    draw();
    // Keep the keyboard on the item that moved: its same arrow, or the other if at an end.
    const row = list.children[to];
    const same = row.querySelector(`button[data-dir=${direction}]:not([disabled])`);
    (same || row.querySelector("button:not([disabled])")).focus();
  };
  const draw = () => {
    list.replaceChildren(
      ...order.map((item, i) =>
        el(
          "li",
          { class: "order-item" },
          el("span", { class: "order-text", text: item }),
          el("button", {
            type: "button", text: "↑", "data-dir": "up", "aria-label": `Move up: ${item}`, disabled: i === 0,
            onclick: () => move(i, i - 1, "up"),
          }),
          el("button", {
            type: "button", text: "↓", "data-dir": "down", "aria-label": `Move down: ${item}`,
            disabled: i === order.length - 1,
            onclick: () => move(i, i + 1, "down"),
          }),
        ),
      ),
    );
  };
  draw();
  return list;
}

// How a symbol looks in the math box, as LaTeX: theta is \\theta, v0 is v_0.
function symbolLatex(symbol) {
  if (SYMBOL_LOOKS[symbol] && /^[a-z]+$/.test(symbol)) return `\\${symbol}`;
  const sub = symbol.match(/^([A-Za-z]+?)(\d+)$/);
  return sub ? `${sub[1]}_{${sub[2]}}` : symbol;
}

// A formula in words, for screen readers, using the math box's own reader.
function spokenMath(latex) {
  const speak = window.MathLive?.convertLatexToSpeakableText;
  if (!speak) return latex;
  return speak(latex).replace(/<[^>]*>/g, " ").replace(/'/g, "").replace(/[\s,]+$/, "").replace(/\s+/g, " ").trim();
}

// A formula as math, for answers already given. Read-only, so it is only for looking.
function mathView(latex) {
  if (!HAS_MATH_BOX) return el("span", { text: latex });
  const view = document.createElement("math-field");
  view.className = "math-view";
  view.setAttribute("read-only", "");
  view.textContent = latex; // a math box starts from the text inside it
  return view;
}

// The math box: "/" makes a fraction, "^" a power, and words like sqrt or theta turn
// into √ and θ. The buttons under it do the same for anyone using a mouse.
function mathInput(step) {
  const box = document.createElement("math-field");
  box.className = "math-input";
  box.setAttribute("aria-labelledby", `prompt-${step.position}`);
  box.setAttribute("aria-describedby", `symbols-${step.position}`);
  // With a mouse and keyboard the buttons below are enough; on a touch screen the
  // math box opens its own on-screen keyboard, or nothing could be typed.
  if (FINE_POINTER) box.setAttribute("math-virtual-keyboard-policy", "manual");
  const words = { ...MATH_WORDS };
  for (const symbol of step.symbols) {
    if (/\d/.test(symbol)) words[symbol] = symbolLatex(symbol); // typing v0 shows v₀
  }
  // These can only be set once the box is on the page.
  box.addEventListener("mount", () => {
    box.inlineShortcuts = words;
    box.menuItems = [];
  }, { once: true });
  // A second try starts from the first answer, so a small slip is a small fix.
  const first = state.attempt === 2 ? state.results[state.stepIndex]?.firstGiven : null;
  if (typeof first === "string") box.textContent = first;
  // Enter checks the answer, as in the other answer boxes.
  box.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      if (!event.repeat && !box.hasAttribute("read-only")) box.closest("form").requestSubmit();
    }
  }, { capture: true });
  const press = (latex) => {
    box.executeCommand(["insert", latex, { focus: true, selectionMode: "placeholder" }]);
    box.focus();
  };
  const key = (label, latex, name) => el("button", {
    type: "button",
    class: "math-key",
    text: label,
    "aria-label": `Insert ${name}`,
    onmousedown: (event) => event.preventDefault(), // keep the cursor in the box
    onclick: () => press(latex),
  });
  const symbolKeys = step.symbols.map((s) => key(SYMBOL_LOOKS[s] || s, symbolLatex(s), SYMBOL_LOOKS[s] || s));
  const typed = step.symbols.filter((s) => SYMBOL_LOOKS[s]).map((s) => `${s} for ${SYMBOL_LOOKS[s]}`);
  return el(
    "div",
    { class: "expression-box" },
    box,
    el("div", { class: "math-keys", role: "group", "aria-label": "Symbols" }, ...symbolKeys),
    el("div", { class: "math-keys", role: "group", "aria-label": "Math" }, ...MATH_KEYS.map((k) => key(...k))),
    el(
      "p",
      { class: "small muted", id: `symbols-${step.position}` },
      `Type it like a calculator: / makes a fraction and ^ a power. Press the → key to step out of a fraction or power.${typed.length ? ` Type ${typed.join(", ")}.` : ""} Or press the buttons.`,
    ),
  );
}

// If the math box could not load: a plain text box, read the same way.
function textFormulaInput(step) {
  const symbols = step.symbols.map((s) => (SYMBOL_LOOKS[s] ? `${SYMBOL_LOOKS[s]} (type ${s})` : s));
  return el(
    "div",
    { class: "expression-box" },
    el("input", {
      type: "text",
      name: "expression",
      "aria-labelledby": `prompt-${step.position}`,
      "aria-describedby": `symbols-${step.position}`,
      placeholder: "type a formula",
      autocomplete: "off",
      autocapitalize: "off",
      spellcheck: "false",
    }),
    el(
      "p",
      { class: "small muted", id: `symbols-${step.position}` },
      `You can use: ${symbols.join(", ")}. Write * for times, / to divide, ^ for powers, and sqrt( ), sin( ), cos( ). Use brackets: 3m/(2β).`,
    ),
  );
}

function readGiven(form, step) {
  if (step.kind === "choice") {
    const picked = form.querySelector("input[type=radio]:checked");
    return picked ? picked.value : null;
  }
  if (step.kind === "number") {
    const typed = form.querySelector("input[name=number]").value.trim();
    return typed === "" ? null : typed;
  }
  if (step.kind === "expression") {
    const box = form.querySelector("math-field, input[name=expression]");
    const typed = box.value.trim();
    return typed === "" ? null : typed;
  }
  return [...state.order.items];
}

// A short reminder ("Pick one option first."), added under any feedback already
// shown, so the reason a first try was wrong stays on screen.
function remind(form, text) {
  const slot = form.querySelector(".feedback-slot");
  slot.querySelector(".feedback.retype")?.remove();
  slot.append(el("div", { class: "feedback retype", text }));
}

function setFeedback(form, className, ...children) {
  form.querySelector(".feedback-slot").replaceChildren(
    el("div", { class: `feedback ${className}` }, ...children),
  );
}

async function onCheck(event, step) {
  event.preventDefault();
  const form = event.currentTarget;
  const given = readGiven(form, step);
  if (given === null) {
    const ask = { choice: "Pick one option first.", expression: "Type a formula first." };
    remind(form, ask[step.kind] || "Type a number first.");
    return;
  }
  // A second try must be a new answer: the math box starts from the first one.
  if (state.attempt === 2 && typeof given === "string" && given === state.results[state.stepIndex]?.firstGiven) {
    remind(form, "That is your first answer. Change it, then check again.");
    return;
  }
  if (state.busy) return; // a double click must not send the same try twice
  state.busy = true;
  const seconds = Math.max(0, (performance.now() - state.stepStarted) / 1000);
  let result;
  const problem = state.problem;
  try {
    result = await api("/api/answer", {
      nickname: state.nickname,
      problem_id: state.problem.id,
      step_position: step.position,
      given,
      seconds: Math.round(seconds * 10) / 10,
      hints_used: state.hintShown ? 1 : 0,
      attempt: state.attempt,
      started_at: state.problem.started_at,
      variant: state.problem.variant,
    });
  } catch (error) {
    const message = error.status === 409
      ? "This step can't be saved from here any more. Go back to the lesson and start practice again."
      : "Could not reach the practice engine. Try Check again.";
    remind(form, message);
    return;
  } finally {
    state.busy = false;
  }
  if (state.problem !== problem) {
    // The student left this problem meanwhile. The answer is saved, so the skills it
    // changed still update (the course home may be showing them).
    if (result.readable) renderMastery(result.mastery);
    return;
  }
  if (!result.readable) {
    const messages = {
      number: "That could not be read as a number. Type just the number, like 5.48, -240 or 15/2.",
      expression: `That formula could not be read. ${result.why || "Check the brackets and symbols."}`,
    };
    const message = messages[step.kind] || "That answer did not match this step. Pick from the choices shown.";
    remind(form, message);
    return;
  }
  renderMastery(result.mastery, step.skill_name);
  if (state.attempt === 1) {
    state.results[state.stepIndex] = {
      firstTryRight: result.correct,
      firstHint: state.hintShown,
      firstGiven: given,
    };
  }
  const record = state.results[state.stepIndex];
  record.explanation = result.explanation; // why the answer is right, once the step is done
  if (result.correct) {
    record.outcome = state.attempt === 1 ? "first" : "second";
    record.shown = given;
    record.shownLatex = step.kind === "expression" && HAS_MATH_BOX ? given : null;
    return endStep(form, "right", "Right!");
  }
  if (!result.step_done) {
    // A wrong first try: say why, show the hint, and allow one more try.
    state.attempt = 2;
    state.hintShown = true;
    state.stepStarted = performance.now();
    renderSteps();
    const newForm = $("steps").querySelector(".step.current form");
    // The math box keeps the first answer, so only a typed number is repeated here.
    const typed = step.kind === "number" || (step.kind === "expression" && !HAS_MATH_BOX) ? `You typed ${given}. ` : "";
    setFeedback(
      newForm,
      "wrong",
      el("strong", { text: "Not quite. " }),
      typed,
      result.why || "Read the hint below, then try once more.",
    );
    // Why it was wrong, the hint and Check all come into sight, not below the screen.
    newForm.querySelector(":scope > .actions").scrollIntoView({ block: "nearest" });
    return;
  }
  // A wrong second try: show the right answer and move on.
  record.outcome = "shown";
  record.shown = result.right_answer;
  record.shownLatex = HAS_MATH_BOX ? result.right_answer_latex : null;
  endStep(
    form,
    "wrong",
    el("strong", { text: "Not this time. " }),
    result.why ? `${result.why} ` : "",
    "The answer is ",
    record.shownLatex ? mathView(record.shownLatex) : el("strong", { text: answerText(result.right_answer) }),
    record.shownLatex ? "" : ".",
  );
}

function endStep(form, className, ...message) {
  for (const control of form.querySelectorAll("input, button")) control.disabled = true;
  for (const box of form.querySelectorAll("math-field")) box.setAttribute("read-only", "");
  form.querySelector(":scope > .actions").hidden = true; // Check and Show hint are done
  const last = state.stepIndex === state.problem.steps.length - 1;
  const next = el("button", {
    class: "btn primary",
    type: "button",
    text: last ? "Finish problem" : "Next step",
    onclick: () => {
      if (last) return finishProblem();
      state.stepIndex += 1;
      startStep();
    },
  });
  setFeedback(form, className, ...message);
  const why = state.results[state.stepIndex]?.explanation;
  const slot = form.querySelector(".feedback-slot");
  if (why) slot.append(el("p", { class: "explain" }, el("strong", { text: "Why: " }), why));
  slot.append(el("div", { class: "actions" }, next));
  next.focus();
}

// ---------- reporting a problem (T7i) ----------

// Each problem starts with the report folded shut and empty.
function resetReport() {
  $("report").open = false;
  $("report-form").reset();
  $("report-form").hidden = false;
  $("report-done").hidden = true;
  $("report-status").textContent = "";
}

async function onReport(event) {
  event.preventDefault();
  const form = $("report-form");
  const reason = form.elements.reason.value;
  if (!reason) {
    $("report-status").textContent = "Choose what's wrong first.";
    return;
  }
  const problemId = state.problem.id;
  const visit = state.visit;
  const button = form.querySelector("button[type=submit]");
  button.disabled = true;
  $("report-status").textContent = "";
  try {
    await api("/api/report", {
      nickname: state.nickname,
      problem_id: problemId,
      reason,
      note: $("report-note").value,
    });
  } catch (error) {
    if (stillHere(visit) && state.problem?.id === problemId) {
      $("report-status").textContent = "Could not send the report. Try again in a moment.";
    }
    return;
  } finally {
    button.disabled = false;
  }
  if (!stillHere(visit) || state.problem?.id !== problemId) return; // moved on meanwhile
  form.hidden = true;
  $("report-done").hidden = false;
  $("report-skip").focus();
}

// ---------- after a problem ----------

function finishProblem() {
  state.done += 1;
  const right = state.results.filter((r) => r.firstTryRight).length;
  const total = state.problem.steps.length;
  $("summary-title").textContent = `${state.problem.title}: done`;
  $("summary-line").textContent = `Right on the first try: ${right} of ${total} steps.`;
  const skillNames = [...new Set(state.problem.steps.map((s) => s.skill_name))];
  $("summary-skills").replaceChildren(
    ...skillNames.map((name) => {
      const now = state.mastery.find((s) => s.name === name);
      const before = state.levelsBefore[name];
      const level = levelOf(now);
      let text;
      let direction = "";
      if (level !== before.level) {
        text = `${before.level} → ${level}`;
        direction = now.mastery >= before.mastery ? "up" : "down";
      } else if (now.mastery > before.mastery + 0.005) {
        text = `still ${level}, moving up`;
        direction = "up";
      } else if (now.mastery < before.mastery - 0.005) {
        text = `still ${level}, slipped a little`;
        direction = "down";
      } else {
        text = `still ${level}`;
      }
      return el("li", {}, `${asLabel(name)}: `, el("span", { class: direction, text }));
    }),
  );
  renderMastery(state.mastery);
  const finished = lessonDone(state.lesson);
  if (finished) {
    $("summary-line").textContent += " You've mastered every skill in this lesson, so its practice is finished. Keep going for extra practice, or move on.";
  }
  $("summary-next-lesson").hidden = !(finished && nextLesson());
  show("summary-view");
}

init();
