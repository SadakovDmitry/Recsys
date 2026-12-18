# Данные для ДЗ 2

Садаков Дмитрий Андреевич, Б05-331.

[Архив Дзена по ссылке из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0).
Положите скачанный файл в `hw2/` под именем `zen_dataset.tar` или `zen_dataset.tar.gz`.
Распаковывать его заранее не нужно. Ноутбук читает сжатые CSV внутри архива.
Большие целочисленные ID статей сохраняются точно.

В `user_ratings.gz` одна строка соответствует пользователю. Исходные словари
`trainRatings` и `testRatings` содержат явные бинарные оценки статей.
В `item_meta.gz` используются `itemId`, `title` и `content`.
Популярность для эксперимента считается по выделенной истории. Поставляемая
с архивом таблица глобальных частот для обучения не нужна.

Из директории `hw2` в окружении Python 3.9–3.11 выполните:

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 experiments.ipynb
```

Также можно открыть ноутбук в Jupyter и выполнить все ячейки сверху вниз.
Код моделей включён в ноутбук и доступен отдельно в `models/`.
