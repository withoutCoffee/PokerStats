# Poker Simulation & Decision Analysis Engine

Laboratório de experimentação estatística para **Texas Hold'em No-Limit**.

Não é um jogo de poker: é uma engine científica que congela uma situação de mão,
simula milhares ou milhões de vezes, e responde **qual decisão tem o maior valor
esperado** dentro das premissas que você definiu.

```
Decision analysis — BTN AKs vs BB defence (flop)
┌────────────┬───────────┬─────────┬──────────────────┬──────────┬─────────┐
│ Action     │ SD equity │      EV │           95% CI │ Win rate │ Std dev │
├────────────┼───────────┼─────────┼──────────────────┼──────────┼─────────┤
│ raise 25bb │    77.01% │ +30.038 │ +28.29 .. +31.79 │   84.67% │   48.92 │
│ raise 15bb │    77.01% │ +26.402 │ +24.79 .. +28.02 │   84.67% │   45.09 │
│ all-in     │     0.81% │ +19.948 │ +19.06 .. +20.83 │   95.93% │   24.76 │
│ call       │    84.37% │ +19.524 │ +18.37 .. +20.68 │   82.17% │   32.29 │
│ fold       │     0.00% │  +0.000 │   +0.00 .. +0.00 │    0.00% │    0.00 │
└────────────┴───────────┴─────────┴──────────────────┴──────────┴─────────┘
                        all amounts in big blinds

BEST DECISION: raise 25bb
```

> **Tudo em big blinds.** Toda saída — tela, Excel, CSV — é em bb: EV, pote,
> stacks, desvio padrão. O motor guarda fichas inteiras internamente (é o que
> mantém side pots exatos), e a conversão acontece num lugar só,
> `app/application/reporting.py`.

Repare na linha do `all-in`: é a ação que **mais ganha o pote** (95,93%) e mesmo
assim **não é a mais lucrativa**, porque só recebe call de mãos melhores. Deixar
essa diferença visível é o objetivo central do projeto.

---

## Índice

- [Instalação](#instalação)
- [Começando em 2 minutos](#começando-em-2-minutos)
- [Conceitos](#conceitos)
- [CLI](#cli)
- [Arquivos de cenário](#arquivos-de-cenário)
- [Ranges](#ranges)
- [Estratégias](#estratégias)
- [Árvores de decisão](#árvores-de-decisão)
- [Uso via Python](#uso-via-python)
- [Interface Streamlit](#interface-streamlit)
- [Banco de dados e exportação](#banco-de-dados-e-exportação)
- [Arquitetura](#arquitetura)
- [Testes e validação](#testes-e-validação)
- [Configuração](#configuração)
- [Limitações conhecidas](#limitações-conhecidas)

---

## Instalação

Requer **Python 3.12+**.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev,ui,parquet]"
```

Extras disponíveis:

| Extra     | Conteúdo                                    |
| --------- | ------------------------------------------- |
| `dev`     | pytest, pytest-cov                          |
| `ui`      | Streamlit + Plotly (dashboard)              |
| `parquet` | pyarrow (exportação para Parquet)           |

A engine funciona sem `ui` e sem `parquet` — nenhuma dependência de interface é
necessária para simular.

---

## Começando em 2 minutos

```bash
# 1. Equity de uma mão contra outra (enumeração exata quando possível)
python -m app equity "AhKh" "QsQd"

# 2. Equity contra um range, com board
python -m app equity "AhKh" "22+, A2s+, KQo" --board "Kd 8c 2s"

# 3. Validar um cenário sem rodar
python -m app validate scenarios/btn_vs_bb_flop.json

# 4. Rodar a análise de decisão
python -m app simulate scenarios/btn_vs_bb_flop.json --iterations 50000

# 5. Rodar, salvar no SQLite e exportar para Excel
python -m app simulate scenarios/btn_vs_bb_flop.json --export

# 6. Ver o histórico de experimentos
python -m app list
python -m app show 1
```

---

## Conceitos

O projeto separa rigorosamente três coisas que costumam ser confundidas:

| Conceito             | O que é                                                                 |
| -------------------- | ----------------------------------------------------------------------- |
| **Equity**           | Probabilidade de ganhar o pote no showdown, com empates divididos ao meio. Ignora completamente as fichas, as apostas e a possibilidade de o adversário desistir. |
| **EV**               | Fichas ganhas ou perdidas em média, **medidas a partir do ponto de decisão**. Inclui os potes ganhos quando o adversário foldar e as fichas arriscadas. |
| **Variância / Risco**| Dispersão dos resultados. Duas ações com o mesmo EV podem ter risco muito diferente. |

Consequências práticas, todas visíveis nos relatórios:

- **Fold sempre tem EV exatamente 0.** O que já foi investido é custo afundado;
  medir a partir do ponto de decisão torna todas as ações comparáveis.
- **Maior equity ≠ maior EV.** Um all-in pode ter a maior taxa de vitória e o
  pior EV, porque expulsa exatamente as mãos que ele batia.
- **Um ranking pode não ser conclusivo.** Se os intervalos de confiança se
  sobrepõem, o sistema avisa em vez de fingir que decidiu.

---

## CLI

```bash
python -m app --help
```

| Comando    | Função                                                       |
| ---------- | ------------------------------------------------------------ |
| `simulate` | Roda um cenário e imprime a análise de decisão                |
| `equity`   | Calcula equity mão vs mão ou mão vs range                     |
| `validate` | Valida um arquivo de cenário sem executá-lo                   |
| `list`     | Lista os experimentos salvos                                  |
| `show`     | Mostra um experimento salvo                                   |
| `compare`  | Compara vários experimentos lado a lado                       |
| `export`   | Exporta resultados para Excel, CSV ou Parquet                 |
| `dashboard`| Abre a interface Streamlit                                    |

### Opções úteis de `simulate`

```bash
python -m app simulate scenarios/btn_vs_bb_flop.json \
    --iterations 1000000 \    # sobrescreve o valor do arquivo
    --seed 42 \               # reprodutibilidade
    --export \                # gera o .xlsx ao final
    --no-save \               # não grava no banco
    --quiet                   # sem barra de progresso
```

---

## Arquivos de cenário

Um cenário é um JSON validado por Pydantic. **Todos os valores monetários são em
big blinds** — a engine converte internamente para fichas inteiras (100 fichas =
1 bb por padrão), o que mantém side pots e all-ins exatos.

```json
{
  "name": "BTN AKs vs BB defence - flop decision",
  "game": {
    "variant": "NLHE",
    "players": 6,
    "small_blind": 0.5,
    "big_blind": 1
  },
  "players": [
    {
      "position": "BTN",
      "player_id": "Hero",
      "stack": 100,
      "hand": "Ah Kh",
      "is_hero": true,
      "invested": 5
    },
    {
      "position": "BB",
      "player_id": "Villain",
      "stack": 100,
      "range": "22+, A2s+, K9s+, Q9s+, J9s+, T9s, AJo+, KQo",
      "invested": 5,
      "bet": 5,
      "strategy": {
        "kind": "range_based",
        "raise_range": "QQ+, AKs",
        "call_range": "22+, A2s+, KQs, AQo+"
      }
    },
    { "position": "SB",  "stack": 100, "folded": true },
    { "position": "UTG", "stack": 100, "folded": true },
    { "position": "HJ",  "stack": 100, "folded": true },
    { "position": "CO",  "stack": 100, "folded": true }
  ],
  "decision": {
    "street": "flop",
    "board": "Kd 8c 2s",
    "pot": 15,
    "to_call": 5,
    "aggressor": "BB"
  },
  "actions": ["fold", "call", "raise 15", "raise 25", "all-in"],
  "simulation": {
    "iterations": 50000,
    "seed": 12345,
    "confidence": 0.95,
    "store_sample_hands": 20
  }
}
```

### Campos

**`game`** — `variant`, `format`, `players` (2–10), `small_blind`, `big_blind`,
`ante`, `chips_per_big_blind`.

| Campo | Efeito |
| ----- | ------ |
| `format` | `cash`, `tournament`, `sit_and_go` ou `spin_and_go`. **É um rótulo:** fica gravado no cenário, no relatório e no histórico, mas não altera nenhuma regra do motor. |
| `ante` | Em big blinds, postado por todos antes da distribuição. **Altera a simulação** — é o que de fato diferencia um spot de torneio. |

Ambos podem ser definidos pelo **Scenario Builder** na interface.

> **Torneio:** spots de stack curto com ante funcionam, mas o EV é medido em
> **fichas, não em equity de premiação** (não há ICM), os blinds não sobem, e o
> range de call pré-flop dos vilões ignora o preço — o que enfraquece justamente
> os spots de shove/fold. Veja [Limitações conhecidas](#limitações-conhecidas).

**`players[]`** — um por assento:

| Campo      | Significado                                                 |
| ---------- | ----------------------------------------------------------- |
| `position` | `BTN`, `SB`, `BB`, `UTG`, `UTG1`, `LJ`, `HJ`, `CO`…          |
| `stack`    | Stack em big blinds                                          |
| `hand`     | Mão exata (`"Ah Kh"`) — use para o herói                     |
| `range`    | Range em notação padrão — use para os vilões                 |
| `strategy` | Como o jogador decide (ver [Estratégias](#estratégias))      |
| `is_hero`  | Exatamente um jogador deve ser o herói                       |
| `invested` | Fichas já investidas em streets anteriores (bb)              |
| `bet`      | Aposta atualmente na frente do jogador nesta street (bb)     |
| `folded`   | `true` para assentos que já saíram da mão                    |

**`decision`** — o ponto congelado: `street`, `board`, `pot` (total, **incluindo**
a aposta que o herói enfrenta), `to_call`, `aggressor`.

**`actions`** — o que comparar: `"fold"`, `"call"`, `"check"`, `"raise 15"`
(15 bb), `"all-in"`.

**`simulation`** — `iterations`, `seed`, `confidence`, `checkpoint_every`,
`target_standard_error` (parada antecipada), `store_sample_hands`.

> **Sem `decision`** o cenário vira uma simulação de mãos completas: a engine
> distribui e joga mãos inteiras e mede o desempenho de cada estratégia em
> bb/100. Veja `scenarios/strategy_comparison.json`.

---

## Ranges

Notação padrão, separada por vírgula ou espaço:

| Sintaxe          | Significado                                       |
| ---------------- | ------------------------------------------------- |
| `AA`, `AKs`      | Uma classe de mão                                 |
| `22+`            | Todos os pares de 22 para cima                     |
| `ATs+`           | `ATs`, `AJs`, `AQs`, `AKs` (mesma carta alta)      |
| `76s+`           | Conectores subindo: `76s`, `87s`, `98s`…           |
| `JJ-88`          | Intervalo explícito de pares                       |
| `A5s-A2s`        | Intervalo com carta alta fixa                       |
| `AKo:0.5`        | Peso (frequência) de 50%                           |
| `AhKh`           | Combo específico                                    |
| `15%`            | As 15% melhores mãos (medido em combos)            |
| `random`, `100%` | Todas as 1326 mãos                                 |

Entradas posteriores sobrescrevem as anteriores: `"22+, 22:0"` significa
"todos os pares, exceto 22".

O sistema aplica **card removal** corretamente: se o herói tem `AhKh` e o board
mostra `Kd`, os combos de `AKs` em copas e todos os `KK` com `Kd` desaparecem do
range do vilão — e desaparecem em proporções diferentes por classe.

---

## Estratégias

Definidas por `kind` no JSON:

| `kind`                        | Comportamento                                          |
| ----------------------------- | ------------------------------------------------------ |
| `range_based`                 | Sobe com um range, paga com outro, folda o resto        |
| `fixed`                       | Lista ordenada de regras "estas mãos fazem isto"        |
| `decision_tree`               | Árvore de decisão configurável (ver abaixo)             |
| `probability`                 | Mix fixo, ex. fold 20% / call 50% / raise 30%           |
| `random`                      | Uniforme entre as ações legais                          |
| `always_call` / `calling_station` | Nunca folda, nunca sobe                             |
| `always_fold` / `nit`         | Folda para qualquer aposta                              |
| `always_raise` / `maniac`     | Agressão máxima                                         |

### `range_based` em detalhe

```json
{
  "kind": "range_based",
  "raise_range": "QQ+, AKs",
  "call_range": "22+, A2s+, KQs",
  "raise_size": "3bb",
  "continuation_size": "66%",
  "calling_margin": 0.0
}
```

Pós-flop ele usa força de mão numa escala linear por categoria
(0 = carta alta, 11,1 = par, 22,2 = dois pares, 33,3 = trinca, 44,4 = sequência…)
e uma **tabela de tolerância de preço** por categoria: um par paga até uma aposta
de pote, dois pares um pouco mais, sequência ou melhor paga qualquer preço.
`calling_margin` positivo afrouxa (station), negativo aperta (nit).

### Tamanhos de aposta

Aceitos em qualquer campo de tamanho: `"3bb"`, `"2.5x"`, `"75%"`, `"pot"`,
`"0.5p"`, `"min"`, `"allin"`, ou um número absoluto de fichas. Frações do pote
são medidas **depois do call**, como jogadores usam o termo.

---

## Árvores de decisão

Configuráveis em JSON, sem tocar no código, sem `eval`:

```json
{
  "kind": "decision_tree",
  "tree": {
    "name": "btn_opener",
    "tree": {
      "branches": [
        {
          "if": { "fact": "position", "op": "==", "value": "BTN" },
          "then": {
            "branches": [
              {
                "if": { "fact": "hand_strength", "op": ">=", "value": 80 },
                "then": { "action": "raise", "size": "3bb" }
              },
              { "else": { "action": "call" } }
            ]
          }
        },
        { "else": { "action": "fold" } }
      ]
    }
  }
}
```

Condições combinam com `all`, `any`, `not`, e `hand_in` (um range).
Folhas podem ser mistas:

```json
{ "mix": [
    { "frequency": 0.7, "action": "raise", "size": "pot" },
    { "frequency": 0.3, "action": "call" }
] }
```

### Fatos disponíveis

`position`, `num_players`, `players_in_hand`, `is_heads_up`, `is_button`,
`in_position`, `hand`, `hand_class`, `is_pair`, `is_suited`, `board_size`,
`hand_strength`, `hand_percentile`, `preflop_strength`, `street`, `pot`,
`pot_bb`, `stack`, `stack_bb`, `effective_stack`, `effective_stack_bb`,
`to_call`, `to_call_bb`, `pot_odds`, `required_equity`, `spr`, `facing_bet`,
`is_open_pot`, `num_raises`, `last_action`, `bet_size_ratio`.

Um fato desconhecido é rejeitado na construção da árvore, não silenciosamente
ignorado.

---

## Uso via Python

A engine funciona inteiramente sem CLI e sem Streamlit.

```python
from app.domain.cards.card import codes_from_str
from app.domain.game.positions import Position
from app.domain.game.street import Street
from app.domain.game.table_config import TableConfig
from app.domain.ranges.hand_range import HandRange
from app.domain.simulations import (
    CandidateAction, DecisionPoint, MonteCarloEngine,
    PlayerSpec, SimulationConfig, SimulationScenario,
)

BB = 100  # 1 big blind = 100 fichas

scenario = SimulationScenario(
    name="BTN AKs vs BB",
    table=TableConfig(num_players=2, small_blind=50, big_blind=BB),
    players=(
        PlayerSpec(position=Position.BTN, stack=100 * BB,
                   hole_cards=codes_from_str("Ah Kh"), is_hero=True,
                   player_id="Hero", prior_contribution=5 * BB),
        PlayerSpec(position=Position.BB, stack=100 * BB,
                   hand_range=HandRange.parse("22+, A2s+, KQo"),
                   strategy={"kind": "range_based", "call_range": "22+"},
                   player_id="Villain",
                   prior_contribution=5 * BB, street_contribution=5 * BB),
    ),
    decision=DecisionPoint(street=Street.FLOP, board=codes_from_str("Kd 8c 2s"),
                           pot=15 * BB, to_call=5 * BB),
    actions=(CandidateAction.parse("fold"),
             CandidateAction.parse("call"),
             CandidateAction.parse("raise 1500")),
    simulation=SimulationConfig(iterations=100_000, seed=12345),
)

result = MonteCarloEngine().run(scenario)
for action in result.ranked_actions():
    print(f"{action.label:<12} EV={action.ev / BB:+7.3f} bb  "
          f"equity={action.equity:.2%}  σ={action.std_dev / BB:.2f}")
print("Melhor:", result.best_action.label)
```

Outros pontos de entrada úteis:

```python
from app.domain.simulations.equity import hand_vs_hand, hand_vs_range
from app.domain.hands import HandRank
from app.domain.game import HandEngine, TableConfig, Action

# Equity exata (enumera todos os runouts quando é barato)
hand_vs_hand("AhKh", "QsQd", "2h 7h 9c").hero_equity   # 0.5424

# Avaliação de mão
HandRank.evaluate("AhKh", "Qh Jh Th 2c 3d").description  # 'Royal Flush'

# Jogar uma mão completa
engine = HandEngine.new_hand(TableConfig(num_players=6), [10_000] * 6)
result = engine.run(lambda state, legal: Action.check() if legal.can_check else Action.call())
```

---

## Interface Streamlit

```bash
python -m app dashboard

# ou diretamente (note: dashboard.py, nunca app.py)
streamlit run app/presentation/streamlit/dashboard.py
```

> O arquivo de entrada **não pode** se chamar `app.py`. O Streamlit coloca o
> diretório do script no início do `sys.path`, então um `app.py` ali sombrearia
> o pacote `app` e todo `from app...` falharia com
> `ModuleNotFoundError: ... 'app' is not a package`.

Seções: **Dashboard**, **Decision Analysis**, **Scenario Builder** (monta
cenários visualmente e salva em JSON), **Ranges** (grid 13×13 interativo),
**Equity Calculator**, **Results History** (comparação de experimentos) e
**Settings**.

A interface nunca contém lógica de poker — ela apenas chama os casos de uso.

---

## Banco de dados e exportação

Os experimentos são gravados em SQLite via SQLAlchemy, **em lote, depois que a
simulação termina**. O banco nunca participa do laço de iteração.

```bash
# Migrations
alembic upgrade head
alembic revision --autogenerate -m "descrição"
```

Trocar para PostgreSQL é só mudar `DATABASE_URL` — a camada de domínio não
conhece SQLAlchemy (há um teste que garante isso).

### Exportação para Excel

```bash
python -m app export --simulation-id 1
python -m app export --scenario scenarios/btn_vs_bb_flop.json --format csv
```

O workbook tem uma aba por assunto: `Summary`, `Actions`, `Equity`, `EV`,
`Players`, `Statistics`, `Iterations` (convergência) e `Hands` (amostras).

### Dataset para Machine Learning

```python
from app.infrastructure.exporters import DatasetExporter
DatasetExporter().export_ml_dataset(result, "dataset", fmt="parquet")
```

Colunas: `state_id`, `position`, `hole_cards`, `board`, `street`, `pot`,
`stack`, `effective_stack`, `action_history`, `opponent_range`, `action`,
`equity`, `ev`, `reward`.

---

## Arquitetura

```
app/
├── domain/              # Poker puro. Sem I/O, sem banco, sem interface.
│   ├── cards/           # Card, Rank, Suit, Deck, SamplingDeck
│   ├── hands/           # Avaliador de mãos, categorias, força
│   ├── game/            # Regras, apostas, side pots, GameState, HandEngine
│   ├── ranges/          # Notação, combos, ranges com peso, card removal
│   ├── strategies/      # Estratégias e sizing
│   ├── decisions/       # Árvores de decisão declarativas
│   └── simulations/     # Monte Carlo, equity, EV, estatística
├── application/         # Casos de uso e validação de entrada (Pydantic)
├── infrastructure/      # SQLAlchemy, repositórios, exporters, RNG
└── presentation/        # CLI e Streamlit
```

Dependências apontam sempre para dentro: `presentation → application → domain`,
e `infrastructure` implementa portas que o domínio não conhece.

### Decisões de projeto que valem saber

**Armazenamento em fichas, exibição em bb.** O conversor é único
(`app/application/reporting.py`), consumido por CLI, Streamlit e exporters. Antes
a divisão estava espalhada por cada renderizador e derivou: a CLI convertia o
desvio padrão, o dashboard não, e a tabela de mãos completas acabou imprimindo
fichas ao lado de big blinds na mesma linha. Um lugar só é o que impede isso.

**Dinheiro em fichas inteiras.** Todo o domínio usa `int`. Ponto flutuante
acumularia erro em milhões de mãos e tornaria side pots e distribuição de fichas
ímpares inexatos. Os arquivos de cenário aceitam big blinds e a conversão
acontece na camada de DTO.

**Avaliador por bitmask com tabelas pré-computadas.** Cada mão vira um único
`int` comparável, com o layout documentado no módulo. Comparar mãos é comparar
inteiros.

**Common random numbers.** Todas as ações candidatas enfrentam exatamente a mesma
sequência de cartas do vilão e de runouts. A comparação entre ações fica muito
menos ruidosa do que os EVs individuais.

**Estatística em uma passada.** Média e variância usam o algoritmo de Welford,
que não sofre o cancelamento catastrófico da fórmula ingênua quando a média é
grande em relação à dispersão — exatamente o caso no poker.

**Reprodutibilidade por derivação de seed.** Um seed mestre gera streams
independentes por iteração via hash, então mudar uma estratégia não desloca as
cartas distribuídas, e a iteração *k* pode ser reproduzida isoladamente.

---

## Testes e validação

```bash
pytest                       # suíte completa rápida
pytest -m slow               # inclui a enumeração exaustiva do avaliador
pytest --cov=app             # com cobertura
pytest tests/simulation -q   # só validação estatística
```

A engine é validada contra matemática conhecida, não contra si mesma:

- **Avaliador:** classifica todas as **2.598.960** mãos de 5 cartas e confere as
  frequências publicadas (40 straight flushes, 624 quadras, … 1.302.540 cartas
  altas), produzindo exatamente **7.462** valores distintos.
- **Equity:** confere contra enumeração exata de todos os C(48,5) runouts —
  AA vs KK = 81,95%, AKo vs QQ = 43,24%, 99 vs AKo = 55,27%, AKs vs 22 = 50,08%.
- **Amostrador:** o Monte Carlo reproduz os valores enumerados dentro do erro
  padrão declarado.
- **Conservação de fichas:** milhares de mãos aleatórias de 2 a 9 jogadores, com
  all-ins e side pots, verificando que nenhuma ficha é criada ou destruída.
- **Regras de aposta:** raise mínimo, all-in curto que **não** reabre a ação,
  opção do big blind, devolução de aposta não pagada, fichas ímpares à esquerda
  do botão.

---

## Configuração

Variáveis de ambiente ou arquivo `.env` (veja `.env.example`):

```
DATABASE_URL=sqlite:///data/poker.db
DEFAULT_SIMULATIONS=100000
LOG_LEVEL=INFO
SIMULATION_LOGGING=false
```

`SIMULATION_LOGGING=true` registra cada ação de cada mão. É lentíssimo e existe
apenas para investigar uma mão específica.

---

## Limitações conhecidas

Vale saber o que o sistema **não** faz, para não superinterpretar os números:

1. **Os modelos de vilão são heurísticas.** `range_based` decide pós-flop por
   categoria de mão e uma tabela de tolerância de preço, não por equity contra o
   range real do herói. A engine calcula o EV corretamente *dado o modelo*; a
   qualidade do modelo é responsabilidade de quem monta o cenário.
2. **O EV depende da continuação assumida do herói.** Depois da ação testada, o
   herói joga com `hero_continuation` (padrão: check/call passivo). Um herói que
   aposta as streets seguintes realiza mais equity. Isso é configurável e está
   documentado justamente porque muda o resultado.
3. **Sem CFR/GTO ainda.** A arquitetura foi preparada para isso (Fase 9), mas
   nada aqui resolve equilíbrio — os resultados são exploratórios contra o modelo
   definido.
4. **Performance.** Cerca de 7.000 mãos completas por segundo em Python puro.
   1 milhão de iterações × 4 ações leva aproximadamente 10 minutos. Paralelização
   por `multiprocessing` está prevista (as estatísticas já suportam merge exato
   entre workers via fórmula de Chan), mas ainda não implementada.
5. **Torneio é parcial.** Stacks curtos, stacks desiguais, side pots e **ante**
   funcionam e são testados, então spots isolados de torneio são confiáveis. O
   que falta:
   - **Sem ICM.** O EV sai em fichas, não em equity de premiação. Numa bolha ou
     mesa final isso pode inverter a resposta correta.
   - **Sem estrutura de blinds.** Não há níveis, aumento de blinds nem premiação.
   - **O call pré-flop dos vilões ignora o preço.** O `call_range` é aplicado
     igual contra um raise de 3bb e contra um shove de 200bb; só o pós-flop
     consulta pot odds. Como torneio *é* decisão de shove/call, o modelo é fraco
     exatamente onde mais importa. Contorno: escreva o `call_range` já pensando
     no tamanho que você está testando.
   - `format` (`tournament`, `sit_and_go`, `spin_and_go`) é aceito e registrado,
     mas não muda regra nenhuma.

---

## Roadmap

- [x] Fase 1–2 — Engine, regras, apostas, side pots
- [x] Fase 3 — Ranges, estratégias, árvores de decisão
- [x] Fase 4–5 — Monte Carlo, EV, estatística, convergência
- [x] Fase 6–7 — SQLite, repositórios, Excel/CSV/Parquet
- [x] Fase 8 — CLI e Streamlit
- [ ] Fase 9 — Paralelização, CFR/GTO, agentes, Machine Learning

---

## Licença

MIT.
