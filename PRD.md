# Plan: Grassroot Personalized Practice

*What I'm building, for whom, and how I'll know it works. The one document to read. Draft, being reviewed section by section.*

**Owner:** me, Jonathon Lockridge, product design intern. **Mentor:** Grassroot Academy's cofounder, who reviews focus and progress at check-ins.
**Last updated:** 2026-12-09

## The bigger aim

A feature that gives each student the best possible learning process for their course, in any subject. For some courses that means step-by-step practice problems, with the engine tracking what the student knows (Bayesian Knowledge Tracing) and picking the next problem from it; for others it means a different kind of learning. Each one has the best code behind it and gets the smallest details right, because those details decide how well a student learns, and it works the same way across every course and every kind of learning. How I get there: I build physics problems by hand to learn what makes practice great, turn that into rules, and then an AI writes for any subject under those rules. Everything is judged on two things: is it easy to use, and does it work (my mentor, 2026-12-03).

## Goal

Build a working demonstration of practice that adapts to the student: problems are solved step by step, every step tells the engine something about what the student knows, and the next problem is chosen on purpose, with a reason. It must work for any course, including ones generated on request, not just one subject.

## What this is and isn't

This is an independent project. It stands on its own, with its own small set of test students, and it is what gets shown and discussed at check-ins. It is designed so it *could* plug into Grassroot's platform later, but nothing here depends on Grassroot's code, data or permission.

The demo is a **mock of Grassroot**: screens that look like Grassroot, where everything except practice is fake. The practice part, both what the student sees and the engine and stored data behind it, is built in full. (Mentor, 2026-11-19.)

## Background

Grassroot Academy (grassroot.academy) is an AI tutoring platform. In Learn mode an AI tutor teaches a concept. In Practice mode the student picks the difficulty and problem types and mixes topics themselves. Any course a student asks for, Grassroot generates. Its blog reported in February 2026 that AI-assisted practice raised students' confidence and problem counts but not their test scores, which is why this plan measures learning, not volume.

## Problem

Students don't know what they don't know. Left to choose, they grind problems they can already do, or jump to ones they aren't ready for and get discouraged. And a plain right-or-wrong answer hides *where* it went wrong: a physics problem has a setup, a principle to apply, some algebra and a final value, and a student can fail at any one of them. A good tutor watches the steps, spots the one that breaks, and picks the next problem to fix exactly that.

## Users

| Who | What they need | How many |
|---|---|---|
| Student trying it (me, friends, classmates, under nicknames) | Solve problems step by step, get a hint on the step they miss, see what they've mastered and why the next problem was chosen | A handful, growing |
| Me (builder) | Change a course's data without touching code; see the record (the log) of what the engine decided and why | 1 |
| Mentor (the cofounder) | See one working thing at each check-in and discuss focus and progress | 1 |
| Grassroot's platform (later, maybe) | A clean way to send answers in and get next problems out | 0 for now |

## How it works, step by step

1. A student picks a course. First, AP Physics C: Mechanics, energy and momentum (`data/ap-physics-c-energy-momentum/`); later, a course generated from a topic or pasted notes.
2. The engine picks a problem. The student answers step one, then step two, and so on, each in one of four ways: pick the next step from a few options, type a number, put steps in order, or type a formula. Each answer is checked immediately. A wrong step gets a hint aimed at that step.
3. Every step answered is recorded with its skill, right or wrong, time taken and hints used. The engine updates its estimate of the student's mastery of that skill.
4. The next problem is chosen by rules (see *Decisions so far*) and comes with a one-line reason, such as "Last time you set up the energy equation right but lost the sign of friction's work in step 3." The screen shows clearly, with a visible marker, when a problem was picked as a follow-up, and which skill and step it targets. The reason comes before the problem, on its own, as "You're doing this problem because ...", so the student thinks about one thing at a time (my mentor, 2026-12-10).
5. After a practice session the student sees their mastery per skill and the reasons behind the problems they got.
6. I read the record: did the engine flag the step the student actually struggled with?
7. At a check-in, one working piece is shown and the next focus is agreed.

## Unusual cases

- New student with no history: a short diagnostic, one problem per main skill, instead of guessing.
- A wrong step answered in under 3 seconds looks like a guess and moves mastery less.
- A one-step problem: just a problem with one step. Multiple choice still works.
- A step with more than one correct move, in any subject: a wrong-looking answer that is really another correct method must not count against a skill. For now each step's question names its goal, so only one answer fits; this is checked by hand when problems are written, and generated problems will need the same check.
- A course with no prerequisite information (likely for generated courses): the prerequisite rule switches off, the rest still works.
- A generated course whose data fails the checks (a step with no answer, a skill nobody uses): rejected before any student sees it.
- Nothing left that fits the rules: relax them in order (a different difficulty, then a problem seen earlier today, then any skill), and if AI generation is switched on, a generated variant. Never come up empty while any problem exists.

## How I'll know it works

- **It finds the struggle.** With test students, the step the engine flags as weak matches what the student says they struggled with in most practice sessions (target: 4 of 5).
- **Learning, not volume.** The main measure is how much a student learns per minute of practice. Realistic simulated students, who need the basics first, must do better with the engine's order than with a random or a fixed order on both counts: more of them learn every skill, and they know more after 100, 200 and 300 steps. The simpler simulated students only need the first count (my decisions, 2026-11-22 and 2026-11-26). With real test students, scores on a short check at the end are higher than on the same check at the start.
- **Explainable.** Every pick has a reason a student understands.
- **Works for any course.** Swapping in a second course is a data change, not a code change, and everything still works.
- **Good for its builder first.** I practice with it for the Physics C exam and find the problems and the follow-ups useful before anyone else tries it.
- **Demo-able.** A stranger can try it for fifteen minutes at a check-in with no explanation from me.
- **No personal data.** The data holds nicknames only, no names, emails or ages.

## Not in the first version

- Plugging into Grassroot's platform (see *If it ever plugs into Grassroot*)
- Full lessons; the page shows only a lesson's short notes, because lesson material is Grassroot's job
- Grading essays or free-text answers; steps are choices, numbers, ordering or formulas
- Teacher or parent reports
- Adjusting the mastery method's settings using real student data

## Constraints

- **Money:** $0 to start. Asking an AI service to generate courses or problem variants costs money each time, so it only runs when I run it. I pay for it from my own OpenAI account, with a spending limit; the aim is under $5 for a course's problems (my decision, 2026-11-29).
- **Time:** 12+ weeks at 4 to 6 hours a week, roughly 50 to 70 hours.
- **Tools:** Python 3.12. Data in one local file on this computer (SQLite).
- **Data:** nicknames only, no emails or ages, so test students can be anyone. The record exists to improve the engine and is deleted on request.

## Decisions so far

Each with the strongest argument against it, so I know why later.

1. **A standalone project with a subject-blind engine.** The engine knows nothing about physics or math. A course is data: skills, which skill depends on which, and problems made of steps, each step tagged with one skill. *Against:* without Grassroot's real students, I can't prove it works at their scale. *Safeguard:* test students plus simulated students, and a small fixed set of requests (see *If it ever plugs into Grassroot*) so plugging in later means connecting, not rebuilding.
2. **Problems are step by step, each step checkable, one skill per step.** A wrong step shows exactly where the student is stuck, which a single right-or-wrong answer never can. A step that would need two skills is split into two steps. *Against:* writing step-by-step problems is slower than writing multiple choice, and some subjects resist being cut into checkable steps. *Safeguard:* a one-step problem is allowed, and generation (decision 5) does the bulk writing later.
3. **Mastery per skill as a number from 0 to 1, kept by a standard, explainable method (Bayesian Knowledge Tracing: a few fixed numbers nudge the estimate up after a right step and down after a wrong one), updated after every step.** Works from the first answer and learns nothing from student data; its numbers are set by hand. *Against:* the hand-set numbers may be wrong for these problems. *Safeguard:* test on simulated students before real ones; adjust later if needed. *Tightened 2026-11-20 after a research review (a summary I had made of learning-science studies, "Evidence for adaptive practice design", kept outside this repo):* only a student's first try counts as evidence, and a right first try after a hint counts as half a right answer (my decision, 2026-11-20); the numbers are set so mastery takes about 4 to 6 right steps, not 3 inside one problem; "mastered" means 0.95 plus the last 3 first tries right. *Against:* a student who learns from the hint gets no credit until the next problem. *Safeguard:* the next problem gives that credit, and T6 tunes the numbers.
4. **Next-problem rules:** skills the student is partway through come first (mastery roughly 0.3 to 0.85), prerequisites before what depends on them, revisit skills that are fading, prefer problems at the student's difficulty level, each batch of next problems covers two or three skills, never repeat within a day, always attach a reason. *Against:* rules can feel rigid. *Safeguard:* the rules are a short list I can change in one place, and every pick is recorded with its reason. *Updated 2026-11-20 from the same research:* mastered skills come back for review after 1, 3, 7, 14 and 30 days; a student stuck on a skill for about 8 steps is sent to its weakest prerequisite; problems are chosen so the student should get about 70 to 85% of the steps right; a batch mixes skills and principles. *Against:* the 70 to 85% target and the review gaps are educated guesses, not tested on students. *Safeguard:* named numbers in one place, tuned in T6 and T8.
5. **Courses and problem variants can be generated by an AI model, but only into the engine's data format and only after automatic checks.** *Against:* a generated problem with a wrong answer teaches the wrong thing. *Safeguard:* checks before use; generated problems are marked as generated. *Changed 2026-11-29 (my decision):* the automatic checks alone decide whether a problem goes live, and the work goes into making those checks better; see decision 16.
6. **A web page that mocks Grassroot.** The student practices in a page that looks like Grassroot; only practice works. The page must be easy to use and must show *why* each follow-up problem was picked. I try it first and keep redesigning it until it feels right; test users come after (the first design will not be the last). *Against:* building a page costs time the engine could use. *Safeguard:* the rest of the mock stays fake, and the engine works without the page, so tests do not depend on it. The mock's lesson material is minimal and abstracted but close to what students learn in class: in the product, everything is minimal except the data the practice feature learns from and needs to work (my mentor, 2026-11-26). On the page, a wrong first try at a step gets why it is wrong and its hint, then one more try; a wrong second try shows the answer and moves on (my decision, 2026-11-26).
7. **Python 3.12 with SQLite.** The hard part is the mastery method and checking that it works, which Python is best at. A small web server (FastAPI) serves the practice page. *Against:* a second programming language would be needed if Grassroot's app is written in TypeScript and this ever plugs in. *Safeguard:* the four requests in *If it ever plugs into Grassroot* are few enough to rebuild in another language.
8. **No personal data.** Nicknames only, delete on request. *Against:* none worth the risk.
9. **Every problem starts with "Which principle applies?", and every wrong option says why it is wrong.** Experts sort physics problems by principle, beginners by surface features; and feedback that explains why helps far more than right/wrong alone. Typed numbers accept "1,400" and a copied minus sign, and unreadable text asks the student to retype instead of counting as wrong. (Decided 2026-11-20.) *Against:* longer problems and more writing per problem. *Safeguard:* the course checker refuses a wrong option without its message, so none are forgotten. *Changed 2026-11-29 (my decision):* in AI-written problems the AI decides whether a "which principle" step belongs, instead of every problem starting with one; see decision 16.
10. **A skill that every problem practices is tracked but is never the reason a problem is picked; and when no problem fits the 70 to 85% target, the easiest difficulty comes first (since decision 12, only as a tie-break).** (my decision, 2026-11-20.) *Against:* easy problems dominate until a student is fairly strong (about 0.75 mastery). *Safeguard:* T6 tests whether that slows learning. *Changed 2026-11-29 (my decision):* the course file marks such a skill "general" instead of the engine counting which skills are in every problem, because AI-written problems won't all have that step.

11. **A missed skill keeps coming back until it is right on the first try, with no hint, in 2 other problems, one of them at least 12 hours after the miss (my decision, 2026-11-26); unseen problems come before seen ones; and among equal choices, a batch alternates between unrelated topics.** (From a review of the plan in the style of a university panel, which I approved on 2026-11-22.) One right answer is weak evidence, since a choice step can be guessed; and practice on a new problem teaches more than redoing a remembered one. *Against:* a missed skill takes 2 of every 3 places for longer, which slowed some simulated students. *Safeguard:* new skills and reviews still always get a place, and T6 checks it.
12. **Solid and stretch problems share each batch.** The first pick of a batch looks for a problem the student should get 70 to 85% right ("solid"); the others take the problem with the most still to learn that the student should get at least half right ("stretch"). Each pick says which it is, and says "solid" only when it really is. (my decision, 2026-11-26: stretch by default, with both kinds side by side.) *Against:* in the simulation this costs a few steps compared with stretch only. *Safeguard:* the cost is written down in `selection.py`, and real students in T8 show whether the solid pick helps.
13. **Practice follows a lesson, one problem at a time.** A course lists its units and lessons, following its own curriculum (for AP courses, the College Board's units and topics), and which skills each lesson teaches. After a lesson, practice is mostly on that lesson: a missed step's follow-up still comes first, about 1 problem in 4 is a review from an earlier lesson, and when the lesson has no fresh problem left, it is done for the day instead of drifting elsewhere. (my decision, 2026-11-26.) *Against:* a lesson with few problems runs out fast. *Safeguard:* problem variants (new numbers, same ideas) are the next step, so a skill never comes back as the exact same problem.
14. **Problems are at AP Classroom level, and a skill comes back as a new version, never the same problem.** A problem can be a template: its numbers change within ranges and its setting changes (a crate, a sled, a trunk), and its answers are formulas worked out from the numbers, checked within 2%. Steps can ask for a formula ("derive an expression for v in terms of m, g and h"), which is right when it equals the answer for any values, and a problem can include a graph to read, as AP questions do. Practice prefers problems on skills taught so far in the curriculum. I'm piloting this on lesson 3.2 Work first (my decision, 2026-11-27). *Against:* a template is harder to write and check than a fixed problem. *Safeguard:* the course checker fills in every template many times and checks each version, and I work the pilot problems myself before the other lessons are rewritten.
15. **After my 3.2 tryout: formulas go in a math box, every step says why, and the first step is not always the same.** Formulas are typed in a math box like Desmos ("/" makes a real fraction, with buttons for √, powers and sin/cos), so what I see is what is graded. Each problem states its assumptions and its goal, hints give the idea without working out the numbers, every step explains its answer once it is done, and a lesson shows how many of its skills are mastered. The "which principle" step is mostly the lesson's own principle, but not always: one 3.2 problem asks for a time, which needs Newton's second law first. (my decision, 2026-11-29.) *Against:* the math box adds an outside library to the page. *Safeguard:* it is a widely used free library kept inside the repo, and the page falls back to a plain text box if it fails to load.
16. **AI writes the practice problems, and four automatic checks decide which ones students see.** Lesson material is Grassroot's job, so my feature is the practice after any lesson, in any subject (my mentor: don't spend time perfecting what Grassroot already does). For a lesson, the AI first brainstorms many different problem ideas (a graph to read, find the mistake, "what if this doubled", rank cases, work backward), keeps a varied set, and writes each as a problem in the course format, designing the steps itself. A problem goes live only if it passes all four checks: the course checker on every number version; house rules in code (no hint shows its answer, every step says why); a second AI that sees only the question and must reach the same answers; and an AI reviewer grading it against a written rubric. A failed problem is rewritten up to twice, then dropped. Students can report a problem, and reported problems stop being picked. (my decisions, 2026-11-29: generate then check, OpenAI on my own account, checks alone decide, done when it passes on physics and on AP US History.) *Against:* no check is perfect, so a bad problem can still get through, and an AI reviewer can share the writer's blind spots. *Safeguard:* the checks are independent of each other, the blind solver never sees the answer, every result is saved in a report, and reports from students pull a problem.
17. **Usability and functionality, tested hard, problems written live, and a format that fits each subject.** From my mentor meeting, 2026-12-03. Everything is judged on two things: is it easy to use, and does it work. The main work is testing: AI agents build whole courses and play students again and again, and every failure improves the prompts and checks until each small detail of a problem helps the student learn. Problems are written live, for what a student needs at that moment, instead of ahead of time for every possible case, which would cost too many tokens and too much money. Physics and math problems look alike, but AP US History does not, so each subject gets the format that suits it; for some subjects step-by-step problems won't fit, and one-step questions or a different kind of activity will (far off). Simulated students get different learning types. The Grassroot page grows from a bare mock into something more built out and easy to use (this loosens decision 6). *Against:* writing problems live means a student may wait, and a bad problem has no time to be caught by hand. *Safeguard:* the four checks of decision 16 still run before a student sees a problem, and the agent test runs find failures before real students do. *Decided 2026-12-13 (my decision):* a problem is written one problem ahead: while a student works on the problem just picked, a new one is written and checked in the background for the lesson skill they know least, so nobody waits. A problem that passes joins the course for every student, and the engine's usual rules decide when it is picked.
18. **AP US History starts with source-based problems.** A problem is one source (a cartoon, a speech, a chart) with 3 or 4 questions about it, the way the AP exam asks. Each question is a step tagged with a history skill, such as sourcing or causation, and "put these events in order" uses the ordering step the engine already has. So mastery and the picking rules work for history unchanged; the new work is showing a source with credit to where it came from. A new kind of learning, like short written answers with feedback, waits until this works. (my decision, 2026-12-09.) *Against:* the AP exam also asks for writing (short answers and essays), which multiple-choice steps do not practice. *Safeguard:* writing stays on the Later list, and the T8 tryouts show whether source questions alone help.

## If it ever plugs into Grassroot

Grassroot's platform would talk to the engine with four kinds of request, each carrying an anonymous student id and a secret code that proves it is Grassroot: record a step answer, get the next problems (with reasons), get the student's mastery per skill, and forget a student. At that point Grassroot's rules apply in full: no personal data in the engine, children's and students' data laws (COPPA, FERPA), prompt deletion on request, a production database instead of the local file, and Grassroot's public promise that learner data is never used to train AI models. Nothing in the current plan conflicts with those.

## Similar work, and what I take from it

Looked up 2026-11-18. None of these changes the plan; each is something to borrow at a named step.

- **OATutor** (UC Berkeley, open source, github.com/CAHLR/OATutor). The closest thing to this project: a free tutor that keeps mastery per skill with the same method as decision 3, and by default picks the problem whose skills the student is weakest at. **How this project differs:** its steps usually ask only for the final answer, while mine cut each problem into small steps with one skill each; I also add prerequisites, a reason for every pick, and timing. **Use at:** T3 (its "weakest skill first" rule as a starting point).
- **pyBKT** (same Berkeley group, a free Python tool). Works out the four fixed numbers behind decision 3 from real answers instead of setting them by hand, and can make up simulated students. **Use at:** T6 (simulated students), and later to check the hand-set numbers.
- **Math Academy's "credit flows down" idea.** Getting a hard step right is also quiet practice of the easier skills underneath it, so it can count a little toward them; a miss casts doubt on what is built on top. **Use at:** T2 or T3; see the open question below.
- **Eedi's misconception data.** Each wrong option in a multiple-choice question is a specific common mistake, such as forgetting that friction's work is negative. Then a wrong pick says *why* the student is stuck, not only *that* they are. **Use at:** T1b (write wrong options this way), T8 (compare with what students say they struggled with).
- **SymPy** (a free Python tool that does algebra). It can solve an equation by itself, so a generated problem's answer can be checked automatically before any student sees it. **Use at:** T7, as part of the checks in decision 5.

## Open questions

- [x] Which subject for the first hand-made sample course? **AP Physics C: Mechanics, energy and momentum** (Units 3 and 4, plus center of mass), the unit I'm studying now, so I can judge the problems and test them before the exam. My mentor found linear equations too simple. Problems are mine (or AI-written and checked); course material is Grassroot's job, not mine. (Decided 2026-11-14, changed 2026-11-19 after meeting my mentor)
- [ ] How often are check-ins, and what does my mentor want to see first? (me and my mentor)
- [x] Which AI service writes the practice problems? **OpenAI's, on my own account**, with a spending limit; its secret access code (the key) stays in a private `.env` file that is never uploaded. (my decision, 2026-11-29)
- [x] Web page or not? Yes: a page that mocks Grassroot, with only practice working. (My mentor, 2026-11-19)
- [ ] How many test students can I get, and when? Needed by step T8. (me)
- [ ] Should this eventually plug into Grassroot? Ask once there is something to show. (my mentor)
- [x] When they clash, which wins: the problem with the most left to learn, or the one the student should get 70 to 85% right? **Both, side by side** (decision 12). (my decision, 2026-11-26)
- [x] When a student gets a step right, should the skills underneath it also rise a little? Not for now: the only support is company claims, not studies. Revisit after T6. (2026-11-20)
