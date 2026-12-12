# Как ответить на независимую рецензию

На дату подготовки материалов внешний отзыв не получен. Здесь приведён порядок работы с ним. [Текущая статья](../paper/main.pdf) · [Внутренняя проверка](review.md)

1. Согласовать рецензента, указание его имени и публикацию отзыва. Сохранить полученный текст с датой и ссылкой на рассмотренный коммит.
2. Перечислить все замечания по порядку, включая мелкие замечания и вопросы. Для каждого заполнить строку следующей таблицы.
3. При согласии показать правку и результат проверки. Если возражение сохраняется, аргументировать ответ ссылкой на метод, данные или ограничения.
4. Пересобрать материалы, проверить разницу и дать рецензенту ссылку на исправленную версию.

| Номер замечания | Цитата или точное содержание | Ответ автора и основание | Файл, страница, изменение | Проверка и коммит | Статус |
|---|---|---|---|---|---|

### Реакция на внутреннюю проверку

В итоговой версии учтены разные способы использования меток, разделены окна выбора и оценки, логиты описаны до и после стандартизации. Для сравнения гибридов показаны контроль без сообщений, цена прогнозирования и разложение AP по очереди. Границы интерпретации даны в тексте статьи и ответах к защите. Это редакционные изменения по пунктам A1–A9 внутренней проверки.

---

## Архив ответов по предыдущей версии


The revised course manuscript and generated tables are available together. [Revised article](../paper/main.pdf) · [LaTeX source](../paper/main.tex)

| ID | Revision and location |
| --- | --- |
| R1 | The introduction identifies the message contribution as the target of inference. Related Work compares tree hybrids, typed architectures and temporal fraud models by data access and problem setting. |
| R2 | Equation (1) excludes time ties for each receiver. The same section defines the event stream and availability assumption. Algorithm 1 checks the prefix rule for training and scoring. |
| R3 | The methods and experiment sections define the matched pairs and the bundle of entity tables with counts. Stage C table captions distinguish the two holdouts from the exploratory test. |
| R4 | The scores paragraph defines the ranking and calibration metrics, the use of early-validation calibration, and the difference between repeated-seed and day-block variation. |
| R5 | The architecture and final sections show complexity, fanout, history and temporal windows. The separate nested-budget curve documents its earlier protocol and common seeds. The subgroup table applies a minimum-positive-count rule. |
| R6 | The timing tables separate fit, score, indexing, history features, sampling and forward scoring. Captions describe hardware, measurement scope, parameter counts and units. |
| R7 | We publish resolved YAML and provenance hashes with aggregate metrics, and link checked commands for a synthetic baseline and a Colab T4 reproduction. |
| R8 | The bibliography prioritizes publisher and proceedings records. The course notes pin the template, and the Makefile builds the manuscript and all three talks. |

The group author line, scientific supervisor and lack of an independent external review are documented in the course notes. The dataset reuse and external-validity limitations remain in the manuscript.
