# Grassroot Personalized Practice

A practice engine that checks every step of a physics problem and picks the student's next problems from the step that went wrong, with a one-sentence reason for each.

The bigger aim: a feature that gives each student the best possible learning process for their course, in any subject. Sometimes that is step-by-step practice problems with Bayesian Knowledge Tracing behind them, sometimes a different kind of learning, always with the smallest details right.

[![CI](https://github.com/jonathon-lockridge/grassroot-personalized-practice-internship/actions/workflows/ci.yml/badge.svg)](https://github.com/jonathon-lockridge/grassroot-personalized-practice-internship/actions/workflows/ci.yml)

I'm Jonathon Lockridge, a high-school student and product design intern at [Grassroot Academy](https://grassroot.academy). I design and lead this project, mentored by Grassroot's cofounder. I wrote the plan ([PRD.md](PRD.md)), chose the subject and the rules for picking problems, and decide how the engine is judged.

Result so far: on 50 simulated students, the engine got 38 to 43 to learn every skill within 600 steps, against 6 to 8 for a teacher's usual order. No real students have used it yet.

Status: the engine, saved student records, the simulated-student test and a practice page all work. On the page, a student reads a short lesson, then practices it one problem at a time. Lesson 3.2 Work is rewritten to AP level: each problem changes its numbers and setting every time, some steps ask me to derive a formula, and one has a graph to read. I tried it and fixed what I found: formulas are typed in a math box like Desmos, every step explains why its answer is right, and each problem states its assumptions and goal. The page now has a course home, navigation that always works, and practice that is easy to follow (step T9). An AI writes the practice problems for the other lessons and for other subjects, behind automatic checks (step T7). After my mentor said my skills felt like topics, not abilities (17 Dec, [his advice](docs/leeland-advice-2026-12-17.md)), every step also names an ability that carries across courses, like "read a graph" or "make an inference from a text", and the course home shows a student's abilities from every course (step T11).

## The idea

A right-or-wrong mark on a whole physics problem hides where it went wrong. The student might have picked the wrong principle, found the wrong force, or slipped on the last line. Here each problem is split into steps, and each step practices one skill, so a wrong step points at the skill the student is stuck on. The engine estimates what the student knows, picks the next problems from that estimate, and tells the student why it picked each one.

The engine knows nothing about physics. A course is a data file of skills, problems, and units and lessons that follow the course's own curriculum, so a new subject means a new file and no new code. A course has as many skills as its material needs. The first course is AP Physics C: Mechanics, energy and momentum, with 17 skills and 26 problems, the unit I'm studying, so I judge every problem as someone learning it.

## What I decided

- **Easy and hard picks side by side.** The plan said to give problems a student should get 70 to 85% right. The first engine gave harder problems instead, because they leave more to learn. I chose to keep both: each batch has a "solid" pick near 70 to 85% and "stretch" picks that are harder but still at least half right.
- **The test that counts uses realistic students.** Of the two kinds of simulated students, I chose the ones that need the basics before advanced skills, as real students do, as the bar the engine must pass.
- **Practice follows the lesson.** After a lesson, practice is mostly on that lesson's skills, one problem at a time, with a follow-up first after a miss and a review from an earlier lesson about 1 problem in 4. Lessons follow the College Board's units and topics.
- **AP-level problems, never the same one twice.** Problems are templates whose numbers and setting change each time, with "derive an expression" steps and graphs like AP questions. I'm piloting this on 3.2 Work.
- **The engine is real, the rest is a mock that grows.** On my mentor's suggestion, the practice page sits inside a minimal mock of Grassroot, close to what students learn in class. After my 2026-12-03 meeting, the mock is being built out so a student can find their way without help.

## Skills and abilities

Each step practices two things. Its skill is what the student needs to know in this course, like "work by a constant force". Its ability is what the student is doing, like "pick the idea that fits", "read a graph" or "make an inference from a text". Every course shares one list of 13 abilities ([data/abilities.json](data/abilities.json)), grouped like the College Board's practices that run across its courses. So an ability a student builds in physics follows them to history or biology. Studies find that skills carry over between subjects less than people expect, so abilities sit beside the course skills and don't replace them.

## An example

A new student works "Box sliding to a stop" and gets step 3 wrong (the box's starting kinetic energy). The engine's next three picks go back to the miss, finish a skill in progress and start a new one. Copied from its output, each line gives the problem's short name, the kind of pick and the reason the student sees:

```text
push_cart      follow_up  Picked for you: you missed step 3 of Box sliding to a stop (Kinetic energy, K = ½mv²), so this problem practices that skill again.
timed_push     partway    You are partway to mastering Find a force from Newton's laws: balanced forces, F = ma, friction = μN, so this problem helps you finish it.
bat_hits_ball  new_skill  This problem starts you on Momentum p = mv and impulse J = ∫F dt = Δp.
```

## How it works

```mermaid
flowchart LR
    A[Student answers a step] --> B[Check the answer]
    B --> C[Update mastery of the step's skill]
    C --> D[Pick the next problems]
    D --> E[Show each pick with its reason]
    E --> A
```

| Part | What it does |
|---|---|
| Checking (`checking.py`) | Marks a step right or wrong by its kind: a choice, a typed number within a set tolerance, items put in order, or a typed formula (right when it equals the answer for any values). Text that is not a number, like "five", asks the student to type again instead of counting as wrong. |
| Mastery (`mastery.py`) | Bayesian Knowledge Tracing. For each skill the engine keeps one number from 0 to 1, how likely it is that the student knows it. A right answer raises it unless it could be a guess, a wrong one lowers it unless it looks like a slip, and practice itself can teach the skill. Only first tries count. A skill is mastered at 0.95 with the last 3 first tries right. |
| Next problems (`selection.py`) | Picks the next problems by the rules below. |
| Storage (`storage.py`) | Every answer is kept and never changed, and mastery is worked out again from that history, so the saved numbers always match it. Each pick is saved with its reason, and a problem a student reports is held back until I check it. Students go by nicknames, and deleting a student removes all of their data. (One SQLite database file.) |
| Simulation (`simulate.py`) | Simulated students with a hidden true knowledge of each skill, used to compare the engine with other orders. |

### How the next problem is chosen

1. A new student gets a short starting check.
2. A missed skill, or one that needed a hint, goes on a watch list. It comes back until it is right in 2 other problems (or in as many as the course has, if fewer), one of them at least 12 hours later.
3. Then come skills in progress.
4. Then reviews of mastered skills after 1, 3, 7, 14 and 30 days.
5. Then new skills whose earlier skills are known.

While a student practices one lesson, its skills come first within each rule, and about 1 problem in 4 is a review from outside it.

Each batch covers two or three skills and, when choices are tied, mixes unrelated topics. The first pick looks for a problem the student should get 70 to 85% right and is labelled "solid" only if one exists. The others are "stretch": the problem with the most left to learn that the student should still get at least half right. There is no randomness.

## Does it work?

No real students have used it yet; T8 will test it on real people. For now it is tested on simulated students: 50 per run, up to 600 steps each, on the physics course. Three ways of choosing the order of problems run on the same students: the engine, random, and an "expert" order a teacher might use (earlier skills first, each skill's problems from easy to hard).

The result that counts uses learning-curve students. They improve a little with each step, more slowly when an earlier skill is missing, and forget a little each day. That is closer to how real students learn. It is a different model from the engine's, so the engine is not graded by its own math. It does share the course's map of which skills build on which, which the engine also uses, so this test favors any order that teaches the basics first.

On both test runs below, the engine got far more students to learn every skill than the teacher's order, and its students knew more at every checkpoint. (The numbers are from the course after my 3.2 Work tryout changes, 2026-11-29, and the engine's are from after T15, 2026-12-23; with the longer problems the teacher's order now rarely finishes within 600 steps.) A test run's seed fixes the simulation's random draws, so the same seed always prints the same report. The engine's rules were tuned on seeds 1, 7 and 11; seed 3 was never used for tuning.

These numbers are for batches of three problems. The page gives one problem at a time, and there the engine does clearly worse: a missed step's follow-up always goes first, so almost every problem is a follow-up. Simulated that way, students know 77% after 300 steps, against 87% in batches of three, 85% in the teacher's order and 80% with random problems (more students and other seeds than the table below). Step T14 built and tested a fix, taking turns between missed skills, the lesson and reviews, which brings it to 85%. It is off until I decide, because a student would wait longer to retry a step they just missed.

| Test run (seed) | Order | Learned every skill (of 50) | Average known after 100 / 200 / 300 steps |
|---|---|---|---|
| 1 | Engine | 37 | 45% / 69% / 85% |
| 1 | Expert | 6 | 43% / 67% / 84% |
| 1 | Random | 8 | 36% / 62% / 79% |
| 3 | Engine | 37 | 46% / 69% / 86% |
| 3 | Expert | 8 | 43% / 67% / 84% |
| 3 | Random | 3 | 36% / 62% / 79% |

"Learned every skill" counts students who truly knew every skill at once within 600 steps. "Average known" is the students' average true knowledge.

A second test uses simpler, BKT-like students: each one follows the same kind of model as the engine (knows a skill or not, with guesses and slips, at its own chances) and can learn advanced skills before the basics, which real students mostly cannot. With them the engine still gets the most students to the finish (48 and 45 of 50 on seeds 1 and 3, against 37 and 36 for expert and 27 and 32 for random). But both other orders are ahead early (on seed 1, 61% for expert and 59% for random against 56% after 100 steps), and the engine catches up by 300 steps. I chose the first kind as the real test because it learns more like real students. The simulated students' settings were fixed before the first run, but they are a model, and real students may learn differently.

## Research behind the design

| What the engine does | Evidence |
|---|---|
| Tracks each skill with Bayesian Knowledge Tracing, mastered at 0.95 | Corbett, A. T., & Anderson, J. R. (1994). Knowledge tracing: Modeling the acquisition of procedural knowledge. *User Modeling and User-Adapted Interaction, 4*(4), 253-278. |
| Holds back a skill until the skills it builds on are known | Gagné, R. M. (1962). The acquisition of knowledge. *Psychological Review, 69*(4), 355-365. |
| Brings mastered skills back after spaced gaps (the growing gaps are a design choice) | Cepeda, N. J., Pashler, H., Vul, E., Wixted, J. T., & Rohrer, D. (2006). Distributed practice in verbal recall tasks: A review and quantitative synthesis. *Psychological Bulletin, 132*(3), 354-380. |
| Mixes topics within a batch | Rohrer, D., & Taylor, K. (2007). The shuffling of mathematics problems improves learning. *Instructional Science, 35*(6), 481-498. |
| Asks "which principle applies?" where choosing it is the hard part | Chi, M. T. H., Feltovich, P. J., & Glaser, R. (1981). Categorization and representation of physics problems by experts and novices. *Cognitive Science, 5*(2), 121-152. |
| Aims solid picks at 70 to 85% right (a result about how machines learn, used here as a rule of thumb, to be checked with real students) | Wilson, R. C., Shenhav, A., Straccia, M., & Cohen, J. D. (2019). The Eighty Five Percent Rule for optimal learning. *Nature Communications, 10*, 4646. |
| Gives stretch picks that are harder but still at least half right | Bjork, R. A. (1994). Memory and metamemory considerations in the training of human beings. In J. Metcalfe & A. Shimamura (Eds.), *Metacognition: Knowing about knowing* (pp. 185-205). MIT Press. |
| Shows a real picture beside a problem when reading it is part of the lesson | Mayer, R. E. (2009). *Multimedia learning* (2nd ed.). Cambridge University Press. |
| Gives every wrong option a message saying why it is wrong | Shute, V. J. (2008). Focus on formative feedback. *Review of Educational Research, 78*(1), 153-189. |

## Project layout

| Path | What it holds |
|---|---|
| `src/practice_engine/models.py` | What a course looks like, and a checker that lists every fault in a course file in plain English |
| `src/practice_engine/checking.py` | Right or wrong for one step |
| `src/practice_engine/formulas.py` | Reads and compares formulas safely (no code is ever run from text) |
| `src/practice_engine/mastery.py` | The mastery estimate (Bayesian Knowledge Tracing), for skills and for abilities |
| `src/practice_engine/abilities.py` | The shared list of abilities that carry across courses (T11) |
| `src/practice_engine/courses.py` | Reads every course in `data/`, so a student's abilities count answers from all of them (T11d) |
| `src/practice_engine/selection.py` | The next-problem rules and their reasons |
| `src/practice_engine/storage.py` | Saved students, answers, picks and reported problems (SQLite) |
| `src/practice_engine/reports.py` | Lists students' reports of a problem, and puts a checked problem back (T7i) |
| `src/practice_engine/simulate.py` | The simulated-student comparison |
| `src/practice_engine/ai.py` | One small interface to the AI service that writes problems, with a scripted stand-in for tests (T7) |
| `src/practice_engine/outline.py` | The AI drafts a minimal outline for a new subject, or says plainly that it needs an answer type the engine lacks (T7h) |
| `src/practice_engine/find_sources.py` | Finds real public-domain sources for each lesson of a subject built around sources (T7h5) |
| `src/practice_engine/archive.py` | Reads documents from Wikisource, with their author, year and licence |
| `src/practice_engine/find_pictures.py` | Finds a real picture (map, diagram, chart, painting, cartoon or photo) for each lesson where one helps (T7h6) |
| `src/practice_engine/commons.py` | Searches Wikimedia Commons and saves small copies of pictures, keeping only free licences |
| `src/practice_engine/polite.py` | Slow, polite requests to the free archives, with retries when they are busy |
| `src/practice_engine/generate.py` | The AI brainstorms, writes and rewrites problems for a lesson; also a command for one lesson (T7) |
| `src/practice_engine/generation_checks.py` | The automatic checks an AI-written problem must pass before a student sees it (T7) |
| `src/practice_engine/live.py` | Writes the next problem one ahead while a student practices (T7g) |
| `src/practice_engine/api.py` | A small web server (FastAPI) that connects the practice page to the engine |
| `src/practice_engine/page/` | The practice page, inside a minimal mock of Grassroot |
| `data/abilities.json` | The abilities every course shares (draft, 13) |
| `data/ap-physics-c-energy-momentum/` | The physics course and its sources |
| `data/ap-us-history-period-3/` | Nine real primary sources for AP US History, 1754 to 1800, copied word for word from the Avalon Project |
| `tests/` | The automated tests, one file per part |
| `PRD.md` / `TODO.md` | The plan, and the small numbered steps of the work |
| `pyproject.toml` | The project's name, the tools it needs and their settings |
| `.github/workflows/ci.yml` | The checks GitHub runs on every push |
| `.env.example` | The names of the private settings (none needed to run the page) |

## Run it

You need Git and Python 3.12 or newer.

```bash
git clone https://github.com/jonathon-lockridge/grassroot-personalized-practice-internship.git
cd grassroot-personalized-practice-internship
python3 -m venv .venv                         # a private folder of tools for this project
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                     # run the tests
python -m practice_engine.simulate --seed 1   # the simulated-student comparison, about 7 seconds
python -m practice_engine.simulate --seed 1 --types all   # every kind of student (T10), about 40 seconds
uvicorn practice_engine.api:app --reload      # the practice page; open http://127.0.0.1:8000
python -m practice_engine.reports             # problems students reported; --clear ID puts one back
```

With an OpenAI key in a `.env` file (copy `.env.example`), the page also writes new problems one ahead while I practice, and `GET /api/live` says what it has written and spent. The same key runs the commands for a new subject:

```bash
python -m practice_engine.outline "AP US History, Period 3" --folder ap-us-history-period-3
python -m practice_engine.find_sources ap-us-history-period-3 --budget 0.25
python -m practice_engine.find_pictures ap-us-history-period-3 --budget 0.10
python -m practice_engine.generate ap-us-history-period-3 --lesson <lesson id> --count 3 --budget 1
PRACTICE_COURSE=data/ap-us-history-period-3/course.json uvicorn practice_engine.api:app
```

Before each commit, with the `.venv` folder active (`source .venv/bin/activate`), run `ruff format . && ruff check . && pytest -q`. GitHub runs the same checks on every push (there `ruff format --check .` only checks the layout instead of fixing it), plus a check that no secret was committed.

## Roadmap

- T7, AI-written practice problems (paused for T11, eight of eleven steps done, and most of T7h): for a lesson in any subject, an AI writes problems in the course format, live while a student practices. For a new subject it drafts a minimal outline first; history problems are built around real sources. A problem reaches students only if it passes four automatic checks: the course checker, house rules in code, a second AI that must solve it blind and agree, and an AI reviewer with a written rubric. AI agents test it by building whole courses again and again. Done when it passes on physics and on AP US History.

  Real runs so far (each problem got up to 3 tries before it was dropped):

  | Course | Passed | Cost |
  |---|---|---|
  | AP Physics C (lessons 3.2 and 4.1) | 6 of 6 | $0.31 |
  | AP US History (lessons 3.3, 3.4, 3.7, 3.8–3.9, 3.10) | 9 of 33 | $2.31, plus $0.03 for the outline |

  In agent test runs (T7k, 2026-12-22), AI agents write problems and AI students work through them. The same lessons ran before and after a round of fixes, 6 problems each. The cost is for writing them:

  | Subject | Passed before | Passed after | Cost before | Cost after |
  |---|---|---|---|---|
  | AP Physics C | 4 of 6 | 5 of 6 | $0.47 | $0.35 |
  | Algebra 1 | 5 of 6 | 6 of 6 | $0.24 | $0.23 |
  | AP US History | 1 of 6 | 3 of 6 | $0.49 | $0.45 |

  A second round, on other lessons, was cut short: physics passed 4 of 4 and US History only 1 of 6, so history is still the weak spot. These are small numbers, and agents never get bored or give up, so they can't replace real students (T8).

  Most US History drops were the AI reviewer finding wrong options that were too easy to rule out, or hints that gave the answer away. Two changes helped most: stricter writing rules, which cut hint faults from 28% to 11% of tries, and six more sources. With the new sources, lesson 3.8–3.9 went from 0 of 3 (twice) to 3 of 3. That showed every lesson needs sources of its own, so the engine now finds them itself for any subject, from the free Wikisource library (T7h5). On a subject it had never seen (the Industrial Revolution in Britain), it found its own sources and 4 of 4 problems passed, for $0.35. Pictures work the same way (T7h6): for a lesson where a picture helps, the engine finds a real one on Wikimedia Commons with a free licence, the AI looks at it before it is kept, and the page shows it with its credit. First runs found pictures for 9 of 17 lessons on two new subjects (biology and the First World War), and the first problem built on a picture passed, on a 1912 political cartoon.
- T11, abilities that carry across courses, is done: every step names one, and a student's abilities count answers from every course. A small head start from another course is built but off.
- T10 is done: with realistic students, the engine gets at least as many students to learn every skill as the other orders for fast, slow, forgetful, guessing and impatient students, and keeps the most impatient ones from quitting. It knows less early on for fast learners and guessers. T13 tested four fixes: one helped, by about one step, and is off for now.
- T14 is done: taking turns between missed skills, the lesson and reviews helps simulated students when practice is one problem at a time, as on the page. It is off until I decide.
- T15 is done: a missed step can now be cleared on every skill, also on the five physics skills with only two problems.
- T8, real students: try it with friends and classmates under nicknames, with the same five-question check before and after.

## Design decisions

Every decision, with the strongest argument against it, is in [PRD.md](PRD.md).

## License

MIT, see [LICENSE](LICENSE). The physics problems were written for this project; topics and formulas follow the College Board's AP Physics C: Mechanics course (see [SOURCES.md](data/ap-physics-c-energy-momentum/SOURCES.md)). The math answer box is MathLive (MIT licence), kept in `src/practice_engine/page/vendor/mathlive/` with its licence. Pictures found on Wikimedia Commons keep their own licence, which the page shows with the author's name and a link wherever the picture appears.
