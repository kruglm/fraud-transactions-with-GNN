# Временные графовые сообщения для выявления мошеннических транзакций

*Temporal Graph Message Passing for Fraud Detection*

Исследовательский проект GBDT–GNN. Научный руководитель — В. В. Китов.

| Формат | Исходник | PDF |
| --- | --- | --- |
| O-slide · один слайд до минуты | [o_slide.tex](o_slide.tex) | [o_slide.pdf](o_slide.pdf) |
| M-talk · промежуточный доклад | [m_talk.tex](m_talk.tex) | [m_talk.pdf](m_talk.pdf) |
| F-talk · основная презентация | [main.tex](main.tex) | [main.pdf](main.pdf) |

[Сценарии, ориентиры репетиции и вопросы аудитории](talk_script.md)

Слайды используют общий стиль [Beamer](course_style.tex), векторные графики и заголовки с основным тезисом. Регламент O-slide задан в лекции 6. В лекции 9 для M-talk указан рассказ на несколько минут. Для F-talk применяйте регламент конкретного выступления.

Из корня репозитория подготовьте фигуры и соберите все три файла. Нужны зависимости проекта, XeLaTeX-совместимый Tectonic, пакеты Beamer и шрифт Liberation Sans.

    python scripts/generate_course_figures.py
    (
      cd slides
      for deck in o_slide m_talk main; do
        tectonic "$deck.tex"
      done
    )

Для итоговой версии F-talk сформируйте полный отчёт этапа C с парными суточными интервалами, затем запустите **python scripts/generate_course_figures.py --final** и заново выполните сборку TeX. Команда сверяет все пять seed, когорты, фиксацию финалистов и парные интервалы. Она создаёт файл verified_c.tex только по верифицированному этапу C. При отсутствии этого файла main.tex выбирает версию A/B. [Протокол и таблицы](../results/architecture_search/README.md)

Архив содержит [презентацию отдельной подтверждающей серии](confirmatory.pdf), её [исходник](confirmatory.tex) и [сценарий](talk.md). [Историческая презентация](slides.pdf) сохранена.
