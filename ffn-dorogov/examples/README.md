# Галерея примеров

Примеры идут от вычисления одного ядра до сборки многослойной нерегулярной
сети. Каждый запускается отдельно после [установки проекта](../README.md#установка-и-демонстрация).

```sh
uv run examples/01-single-kernel/example.py
```

Запускайте команду из корня проекта. Скрипт сохраняет `contacts.svg`,
`modules.svg` и `topology.json` рядом с `example.py`. Чтобы записать файлы
в другой каталог, передайте его путь последним аргументом.

В JSON массив `matrices` содержит по одной топологической матрице на слой.
Строка соответствует адресу рецептора, столбец — адресу аксона.
Ноль обозначает отсутствие связи, значение `Z + 1` — связь внутри ядра
с номером `Z`. Адреса и номера ядер начинаются с нуля. Веса преобразований
заданы в коде примеров. Для регулярных сетей JSON содержит основания `P`, `G`
и имя функции топологии, а где применимо — слова `Tu`, `Tv`, `Tz` или ранги `R`
и позиции расширения `A`. Для нерегулярных сетей сохранены размеры полей
`fP`, `fG`, ранговые матрицы и векторы связей.

## 01. Одно ядро

Ядро `2 × 2` вычисляет два выхода. Скрипт сравнивает результат с умножением
входного вектора на матрицу весов.

[Код](01-single-kernel/example.py) · [JSON](01-single-kernel/topology.json) · [Контакты](01-single-kernel/contacts.svg) · [Модули](01-single-kernel/modules.svg)

![Схема одного ядра с двумя входами и двумя выходами](01-single-kernel/modules.svg)

## 02. Преобразование Адамара

Четыре отсчёта проходят через два слоя одинаковых ядер Адамара. Результат
совпадает с преобразованием по плотной матрице, построенной произведением Кронекера.

[Код](02-hadamard/example.py) · [JSON](02-hadamard/topology.json) · [Контакты](02-hadamard/contacts.svg) · [Модули](02-hadamard/modules.svg)

![Два слоя ядер Адамара для четырёх отсчётов](02-hadamard/modules.svg)

## 03. Трёхслойная регулярная сеть

Сеть `8 → 8` с основаниями `[2, 2, 2]`. Граф контактов показывает связи внутри
ядер, схема модулей — соединения между их портами. Для построения достаточно
оснований и функции топологии.

[Код](03-regular-visualization/example.py) · [JSON](03-regular-visualization/topology.json) · [Контакты](03-regular-visualization/contacts.svg) · [Модули](03-regular-visualization/modules.svg)

![Три слоя регулярной сети с восемью входами и выходами](03-regular-visualization/modules.svg)

## 04. Адресация в смешанных основаниях

Для ядра во втором слое скрипт переводит номера локальных портов в глобальные
адреса и обратно. В JSON сохранены знаковые коды топологических слов.

[Код](04-mixed-radix-addressing/example.py) · [JSON](04-mixed-radix-addressing/topology.json) · [Контакты](04-mixed-radix-addressing/contacts.svg) · [Модули](04-mixed-radix-addressing/modules.svg)

![Глобальные адреса контактов сети со смешанными основаниями](04-mixed-radix-addressing/contacts.svg)

## 05. Прямоугольное преобразование

Ядра `3 × 2` первого слоя сокращают шесть входов до четырёх. Второй слой
смешивает полученные компоненты попарно.

[Код](05-rectangular-transform/example.py) · [JSON](05-rectangular-transform/topology.json) · [Контакты](05-rectangular-transform/contacts.svg) · [Модули](05-rectangular-transform/modules.svg)

![Два слоя сети с шестью входами и четырьмя выходами](05-rectangular-transform/modules.svg)

## 06. Комплексное БПФ

Сеть с основаниями `[2, 3]` вычисляет спектр шести отсчётов. Скрипт показывает
перестановку входа, фазы ядер и проверку по `numpy.fft.fft`.

[Код](06-mixed-radix-fft/example.py) · [JSON](06-mixed-radix-fft/topology.json) · [Контакты](06-mixed-radix-fft/contacts.svg) · [Модули](06-mixed-radix-fft/modules.svg)

![Контакты топологии БПФ для оснований два и три](06-mixed-radix-fft/contacts.svg)

## 07. Пользовательская компактная топология

Функция `reversed_words` обращает порядок разрядов во всех словах. Сравните
адреса контактов с примером 06 при тех же основаниях `[2, 3]`.

[Код](07-custom-topology/example.py) · [JSON](07-custom-topology/topology.json) · [Контакты](07-custom-topology/contacts.svg) · [Модули](07-custom-topology/modules.svg)

![Контакты сети с обратным порядком разрядов](07-custom-topology/contacts.svg)

## 08. Регулярная сеть с рангом 2

Ранг `2` между первыми двумя слоями расширяет смежные поля. `A` задаёт
позицию дополнительного разряда. Скрипт вычисляет сеть и оценку `Sf, E`.

[Код](08-ranked-regular/example.py) · [JSON](08-ranked-regular/topology.json) · [Контакты](08-ranked-regular/contacts.svg) · [Модули](08-ranked-regular/modules.svg)

![Схема регулярной сети с удвоенным полем на первой межслойной границе](08-ranked-regular/modules.svg)

## 09. Нерегулярная ранговая сеть

Два ядра первого слоя соединены с тремя ядрами второго. Ранговая матрица
задаёт число связей между каждой парой ядер, поля которых имеют разные размеры.

[Код](09-ranked-irregular/example.py) · [JSON](09-ranked-irregular/topology.json) · [Контакты](09-ranked-irregular/contacts.svg) · [Модули](09-ranked-irregular/modules.svg)

![Схема нерегулярной сети из двух слоёв с разными размерами ядер](09-ranked-irregular/modules.svg)

## 10. Сеть из разреженных ранговых матриц

Две CSR-матрицы описывают переходы `2 → 3 → 2` ядер. Скрипт вычисляет размеры
смежных полей из сумм рангов, сопоставляет адреса портов и проверяет выходы
трёхслойной сети.

[Код](10-sparse-rank-matrices/example.py) · [JSON](10-sparse-rank-matrices/topology.json) · [Контакты](10-sparse-rank-matrices/contacts.svg) · [Модули](10-sparse-rank-matrices/modules.svg)

![Схема трёхслойной нерегулярной сети из двух CSR-матриц](10-sparse-rank-matrices/modules.svg)
