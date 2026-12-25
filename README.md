# Лабораторная работа № 13

## Финальный проект. Оптимизация и профилирование параллельных программ

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Явная схема для двумерного уравнения теплопроводности из ЛР10 в том виде, в каком она дана в лекции 10, —
профилирование, поиск узких мест и пошаговая оптимизация по лекции 14: векторизация шага, обмен без
«цепочки», отложенные запросы, перекрытие счёта и пересылок. Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab13/`.

```bash
mpiexec -n 4 python src/heat13.py --stage lecture --M 100
mpiexec -n 4 python src/heat13.py --stage numpy
mpiexec -n 4 python src/heat13.py --stage shift
mpiexec -n 4 python src/heat13.py --stage persistent
mpiexec -n 8 python src/heat13.py --stage overlap --dims 2
mpiexec -n 4 python src/heat13.py --stage numpy --profile prof
```

Стадии (`--stage`) — исходная программа и она же после каждой оптимизации:

| Стадия | Что изменено по сравнению с предыдущей |
|---|---|
| `lecture` | исходная программа лекции 10: шаг двойным циклом, обмен «цепочкой» `Sendrecv` |
| `numpy` | шаг векторизован (срезы `numpy`) |
| `shift` | обмен без цепочки: все шлют вправо и принимают слева одновременно, затем наоборот (лекция 14) |
| `persistent` | отложенные запросы `Send_init`/`Recv_init`, все направления одним `Startall` + `Waitall` |
| `overlap` | пока идут пересылки, считаются внутренние узлы; после `Waitall` — узлы у границы блока |

`--dims 1` — «линейка» (делится x), `--dims 2` — «сетка». `--N` — число интервалов по x и y (200), `--M` — число
шагов (4000), `--tau` — шаг по времени ($10^{-3}$; для $N = 1000$ схема устойчива при $10^{-4}$). Программа
печатает время расчёта и его фазы (счёт, обмен, ожидание в `Waitall`) — максимум по процессам — и хеш последнего
слоя. С `--profile DIR` каждый процесс записывает профиль `cProfile` в `DIR/rank<k>.prof`; посмотреть его
можно так: `python -m pstats DIR/rank0.prof`, затем `sort tottime` и `stats 10`.

```bash
mpiexec -n 12 python src/chain_demo.py
```

`chain_demo.py` делает один обмен соседними строками сразу после `Barrier` — «цепочкой» из лекции 10 и
сдвигом из лекции 14 — и печатает, через сколько микросекунд его закончил каждый процесс.

## Проверка

```bash
python scripts/check.py
```

Около минуты: каждая стадия на 1, 2, 3, 4, 6, 7 процессах, на «линейке» и на «сетке», сверяется побитно
(по хешу последнего слоя) с последовательной схемой ЛР10.

## Замеры

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 17 минут; на время замеров лучше закрыть тяжёлые программы) запускает `profile` —
профили исходной программы и стадий после оптимизаций, `chain` — `chain_demo.py` на 2–16 процессах, `stages` — время шага всех стадий на 1–16 процессах при
$N = 200$, на «линейке» и на «сетке», и `large` — то же при $N = 1000$; отдельный эксперимент —
`python scripts/benchmark.py profile`. `analyze.py` строит `report/*.png`, `report/*.csv` и выдержки из
профилей `report/profile_top.txt`.
