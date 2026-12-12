# Подготовка к возможной публикации

**Построение информативных временных графов и гибридных моделей для выявления мошеннических транзакций**

Автор учебной работы — Синавчиан Никита Александрович, Московский государственный университет имени М. В. Ломоносова, факультет вычислительной математики и кибернетики, кафедра математических методов прогнозирования. Научный руководитель — В. В. Китов. Английское написание имени для подачи, состав авторов и контакт для переписки требуют подтверждения. Журнал не выбран, материалы не отправлялись.

[Статья и английские метаданные в приложении](../paper/main.pdf) · [Исходник](../paper/main.tex) · [Библиография](../paper/references.bib) · [Векторная графика](../figures/final/) · [Сборка комплекта](../docs/reproducibility.md)

Команда `make package` создаёт `artifacts/final-paper.zip` с PDF, файлами TeX, BibTeX, числовыми таблицами, используемыми рисунками, стилем, лицензией шаблона и инструкцией. В [GitHub Actions](https://github.com/kruglm/fraud-transactions-with-GNN/actions/workflows/research-ci.yml) архив включён в комплект `course-materials`.

## Площадки для обсуждения

| Журнал | Близкая работа | Что обосновать перед подачей |
|---|---|---|
| IEEE Open Journal of the Computer Society | [Временные и реляционные модели транзакций](https://ieeexplore.ieee.org/document/11692599) | Объяснить, какую дополнительную информацию даёт сравнение моделей на одном наборе и нескольких временных окнах. |
| Expert Systems with Applications | [Контекст и адаптивная агрегация соседей, запись Crossref](https://api.crossref.org/works/10.1016/j.eswa.2024.125473) | Обсудить применимость при ограничении числа проверок и необходимость дополнительного набора данных. |
| IEEE Transactions on Neural Networks and Learning Systems | [Реалистичный протокол обнаружения мошенничества](https://pubmed.ncbi.nlm.nih.gov/28920909/) | Оценить достаточность методического вклада и доказательств переноса. Понадобится более полная модель задержек получения ответов. |

Для сопоставления времени расчёта полезна работа [BRIGHT в материалах CIKM](https://arxiv.org/html/2205.13084). Измеренное пакетное время нельзя напрямую перевести в задержку отдельного платежа.

После выбора площадки проверить по её текущим правилам тип и язык статьи, требования к шаблону и объёму, рецензированию, репозиторию, предшествующему распространению, данным и раскрытиям. Согласовать авторство и порядок имён, роль руководителя, контакты, сведения о финансировании и конфликтах интересов. Добавлять в письмо только подтверждённые заявления. Отправка возможна по решению автора.

## Черновик письма редактору

Dear Editors,

Please consider our manuscript *Informative Temporal Graph Construction and Hybrid Models for Fraud Detection* for review. We examine which earlier transactions provide useful information for ranking suspected fraud and how the answer depends on the number of cases a team can investigate.

Using IEEE-CIS data, we compare historical neighbourhoods and isolate the effect of messages within a CatBoost and neural network stack. We account for the labels used to fit the stack and compare it with direct training of the tree model on those labels. The improvement in average precision over a matched stack without messages concentrates between ranks 1,001 and 5,000. Fewer cases are found among the first thousand flags. The paper discusses the limits of inference from a previously examined test period.

The accompanying [repository](https://github.com/kruglm/fraud-transactions-with-GNN) provides source code, configurations, aggregate results and reproduction instructions. Access to the underlying data is subject to the competition terms.

Thank you for considering the manuscript.
