# Course materials and editorial decisions

The supplied 228-page `m1p_2026.pdf` is the primary course source for this project. The references below use the page number in a PDF viewer. The original course slides remain with the project author. The public course and template links provide context for readers outside the course. [Course site](https://m1p.org/index.php/My_first_scientific_paper)

| Requirement | Course PDF | Project artifact |
| --- | --- | --- |
| GitHub research project, visible source and results | Lecture 1, pp. 6–16 | [Repository overview](../README.md) and [reproduction](reproducibility.md) |
| Abstract, keywords and thematic literature comparison | Lecture 3, pp. 52–65 | [Article](../paper/main.pdf) and [literature review](../linkreview.md) |
| Introduction, mathematical problem and constraints | Lecture 4, pp. 67–85 | Article Sections 1–3 |
| Computational comparison and visualization of the idea | Lectures 5–6, pp. 86–125 | Article Sections 4–6 and [figures](../figures/) |
| Method and numerical error analysis | Lectures 7–8, pp. 126–161 | Article formulas, pseudocode, paired windows and subgroup analysis |
| Whole paper and intermediate talk | Lecture 9, pp. 162–180 | [Article](../paper/main.pdf) and [M talk](../slides/m_talk.pdf) |
| Review and a response to each point | Lecture 10, pp. 181–196 | [Technical review](../reviews/review.md) and [response](../reviews/response_to_review.md) |
| Journal submission after agreeing on the paper and venue | Lecture 11, pp. 197–213 | [Venue research and handoff](../reviews/submission.md) |
| Final presentation, visual clarity and rehearsal | Lecture 12, pp. 214–228 | [F talk](../slides/main.pdf) and [speaker script](../slides/talk_script.md) |

## Article template

The department templates page links to `kisnikser/m1p-template` for the *My First Scientific Paper* research project. We use its `article` class, `[main,final]` style option, numeric `natbib` citations and `unsrtnat` bibliography style. The vendored `paper/neurips_2025.sty` is byte-identical to the template at commit `637f3c9c560d489dd1ee3b3b0d4395e1b12979d3` and has SHA-256 `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`. The template is distributed under the MIT license. Its citation style and section order are retained in the adapted source. [Department templates](https://intsystems.github.io/materials/templates/) · [Template at the reviewed revision](https://github.com/kisnikser/m1p-template/tree/637f3c9c560d489dd1ee3b3b0d4395e1b12979d3) · [Template license](https://github.com/kisnikser/m1p-template/blob/637f3c9c560d489dd1ee3b3b0d4395e1b12979d3/LICENSE)

The full-paper template has no fixed abstract character limit. Pages 53–54 of the lectures give both 200–250 words and 600–900 characters. We use a concise six- or seven-sentence abstract under the full-paper template. Confirm any exact length with the supervisor before submission. The separate Week 1 file is a short exercise with its own limit. [Week 1 exercise](https://m1p.org/index.php/Week_1)

The main article, O-slide and F-talk share the title «Построение информативных временных графов и гибридных моделей для выявления мошеннических транзакций». The intermediate deck retains the earlier research question. The author and supervisor names follow the original coursework title page. The author is Никита Александрович Синавчиан. The supervisor is Виктор Владимирович Китов. The article and repository are in Russian, with an English title, abstract and keywords for journal preparation.

## Presentation and submission

Page 119 gives up to one minute for the one-slide talk. The lecture on the intermediate report gives a several-minute format. The author specified a five-minute final talk. The [timed speech](../slides/five_minutes.md) targets 4:50 including pauses. This duration is a presentation choice, since Lecture 12 does not specify a universal limit. The script gives timings separately from slide content to allow rehearsal and adjustment.

The manuscript is prepared for reading and independent verification. External review, final author sign-off and correspondence with a chosen journal require the research team's involvement. The reviewed course material is instructional context, with the project brief determining the deliverables for this repository.

[Итоговая проверка всех этапов](final_course_checklist.md) · [Ссылки для группы](group_links.md)
