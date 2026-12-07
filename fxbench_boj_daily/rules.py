"""Classic trading rules and random baselines, scored by the same BOJ-priced account as the models.

No model or API is involved. Each rule sees the BOJ candles up to the decision day (the rates table,
which also holds the days before the first decision) and its own previous position, and answers with
long / short / flat. Where the dataset carries FXBench-widened highs and lows (EUR/USD always; USD/JPY when a
published candle lies outside its 9:00/17:00 values) the rules use them, the same values the chart and the
model inputs use."""
import json
import random
import statistics as st

from .dataset import open_condition, load_rate_rows, read_build
from .evaluate import evaluate_condition
from .orders import canonical_json

NUMBER_OF_RANDOM_RUNS = 400
RANDOM_SIDES = ('long', 'short', 'flat')


def candles(root, build_rates_file, pair):
    rows = load_rate_rows(root / build_rates_file)
    high, low = ('fxbench_high', 'fxbench_low') if 'fxbench_high' in rows[0] else ('boj_high', 'boj_low')
    return [dict(date=r['date'], open=float(r['boj_0900']), high=float(r[high]), low=float(r[low]),
                 close=float(r['boj_1700'])) for r in rows]


class RuleLM:
    """Stands in for a language model: answers each request by applying `rule(bars, position, index)`."""

    def __init__(self, rule, bars):
        self.rule, self.bars = rule, bars
        self.index, self.position = 0, 'flat'

    def generate_chat_response(self, messages):
        content = messages[-1]['content']
        observation = json.loads(content if isinstance(content, str) else content[0]['text'])
        day = observation['now'][:10]
        bars = [b for b in self.bars if b['date'] <= day]
        self.position = self.rule(bars, self.position, self.index)
        self.index += 1
        return type('Reply', (), dict(text=canonical_json(dict(side=self.position, reason='rule'))))()


closes = lambda bars: [b['close'] for b in bars]
sma = lambda x, n: sum(x[-n:]) / n


def ema(x, n):
    k, e, out = 2 / (n + 1), x[0], []
    for v in x:
        e = v * k + e * (1 - k)
        out.append(e)
    return out


def rsi(c, n=14):  # Wilder
    gains = [max(b - a, 0) for a, b in zip(c, c[1:])]
    losses = [max(a - b, 0) for a, b in zip(c, c[1:])]
    ag, al = sum(gains[:n]) / n, sum(losses[:n]) / n
    for g, l in zip(gains[n:], losses[n:]):
        ag, al = (ag * (n - 1) + g) / n, (al * (n - 1) + l) / n
    return 100 if al == 0 else 100 - 100 / (1 + ag / al)


def momentum(n):
    def rule(bars, position, index):
        c = closes(bars)[-20:]  # the 20 days the model is shown
        return 'long' if c[-1] > c[-1 - n] else 'short' if c[-1] < c[-1 - n] else 'flat'
    return rule


def contrarian(n):
    flip = dict(long='short', short='long', flat='flat')
    return lambda bars, position, index: flip[momentum(n)(bars, position, index)]


def above_average(n):
    return lambda bars, position, index: 'long' if closes(bars)[-1] > sma(closes(bars)[-20:], n) else 'short'


def ma_cross(fast, slow):
    return lambda bars, position, index: 'long' if sma(closes(bars), fast) > sma(closes(bars), slow) else 'short'


def macd(bars, position, index):
    c = closes(bars)
    line = [a - z for a, z in zip(ema(c, 12), ema(c, 26))]
    return 'long' if line[-1] > ema(line, 9)[-1] else 'short'


def rsi_reversal(bars, position, index):  # buy under 30, sell over 70, close back at 50
    r = rsi(closes(bars))
    if r < 30:
        return 'long'
    if r > 70:
        return 'short'
    if (position == 'long' and r >= 50) or (position == 'short' and r <= 50):
        return 'flat'
    return position


def bollinger(mode):
    def rule(bars, position, index):
        c = closes(bars)[-20:]
        mean, sd, x = st.mean(c), st.pstdev(c), c[-1]
        if x > mean + 2 * sd:
            return 'short' if mode == 'reversal' else 'long'
        if x < mean - 2 * sd:
            return 'long' if mode == 'reversal' else 'short'
        if mode == 'reversal' and ((position == 'long' and x >= mean) or (position == 'short' and x <= mean)):
            return 'flat'
        if mode == 'breakout' and ((position == 'long' and x <= mean) or (position == 'short' and x >= mean)):
            return 'flat'
        return position
    return rule


def turtle(bars, position, index):  # 20-day breakout entry, 10-day opposite exit
    x, previous = bars[-1]['close'], bars[:-1]
    if x > max(b['high'] for b in previous[-20:]):
        return 'long'
    if x < min(b['low'] for b in previous[-20:]):
        return 'short'
    if position == 'long' and x < min(b['low'] for b in previous[-10:]):
        return 'flat'
    if position == 'short' and x > max(b['high'] for b in previous[-10:]):
        return 'flat'
    return position


RULES = {
    '買って持ち続ける': lambda b, p, i: 'long',
    '売って持ち続ける': lambda b, p, i: 'short',
    '何もしない': lambda b, p, i: 'flat',
    '前日の動きに乗る': momentum(1), '前日の動きの逆': contrarian(1),
    '5日の動きに乗る': momentum(5), '5日の動きの逆': contrarian(5),
    '10日の動きに乗る': momentum(10), '19日の動きに乗る': momentum(19),
    '5日平均より上なら買い': above_average(5), '10日平均より上なら買い': above_average(10),
    '20日平均より上なら買い': above_average(20),
    '移動平均クロス 5日×20日': ma_cross(5, 20), '移動平均クロス 5日×25日': ma_cross(5, 25),
    '移動平均クロス 10日×20日': ma_cross(10, 20), 'MACD（12,26,9）': macd,
    'RSI逆張り（14日、30/70）': rsi_reversal,
    'ボリンジャー逆張り（20日±2σ）': bollinger('reversal'), 'ボリンジャー順張り（20日±2σ）': bollinger('breakout'),
    '20日高値・安値ブレイク（タートル）': turtle,
}
# (label, probability of drawing a new side each day, seed offset)
RANDOM = (('ランダム（毎日くじ）', 1.0, 0), ('ランダム（3割の日だけ変更）', 0.3, 10_000))


def random_rule(seed, p_switch):
    r = random.Random(seed)

    def rule(bars, position, index):
        return r.choice(RANDOM_SIDES) if index == 0 or r.random() < p_switch else position
    return rule


def score(rule, data, bars):
    metrics, outputs = evaluate_condition(RuleLM(rule, bars), data)
    return metrics, ''.join(o['action']['side'][0] for o in outputs)


def quantile(values, p):
    return values[round(p * (len(values) - 1))]


EXAMPLE_RULES = ('買って持ち続ける', '売って持ち続ける', '移動平均クロス 5日×20日', 'RSI逆張り（14日、30/70）', 'ボリンジャー順張り（20日±2σ）')


def run_baselines(root, pair, runs=NUMBER_OF_RANDOM_RUNS, *, examples=False):
    """Score every rule once and each random baseline `runs` times on one pair (input text does not matter:
    the rules read the rates table, so the boj-numbers/none inputs stand for all eight conditions)."""
    from pathlib import Path
    root = Path(root)
    data = open_condition(pair, 'boj-numbers', 'none', directory=root)
    build = read_build(root)
    bars = candles(root, build['rates'][pair]['file'], pair)
    result = dict(pair=pair, rules={}, random={})
    for name in (EXAMPLE_RULES if examples else RULES):
        metrics, sides = score(RULES[name], data, bars)
        result['rules'][name] = dict(metrics, sides=sides)
    if examples:
        return result
    for label, p_switch, offset in RANDOM:
        nets, trades = [], []
        for seed in range(runs):
            metrics, _ = score(random_rule(offset + seed, p_switch), data, bars)
            nets.append(metrics['netJPY'])
            trades.append(metrics['tradeCount'])
        ordered = sorted(nets)
        result['random'][label] = dict(
            runs=runs, seeds=f'{offset}..{offset + runs - 1}', meanNetJPY=st.mean(nets),
            quantilesNetJPY={f'{int(p * 100)}%': quantile(ordered, p) for p in (.1, .25, .5, .75, .9)},
            positiveShare=sum(n > 0 for n in nets) / runs, meanTrades=st.mean(trades), netJPY=ordered)
    return result


def format_table(result):
    lines = [f"[{result['pair']}]"]
    for name, m in result['rules'].items():
        lines.append(f"{name}\tnet={m['netJPY']:,.0f}\tgross={m['grossJPY']:,.0f}\ttrades={m['tradeCount']}\t{m['sides']}")
    for label, s in result['random'].items():
        q = s['quantilesNetJPY']
        lines.append(f"{label}\tn={s['runs']}\tmean={s['meanNetJPY']:,.0f}\t10%={q['10%']:,.0f}\t25%={q['25%']:,.0f}\t"
                     f"median={q['50%']:,.0f}\t75%={q['75%']:,.0f}\t90%={q['90%']:,.0f}\t"
                     f"positive={s['positiveShare']:.0%}\ttrades={s['meanTrades']:.1f}")
    return '\n'.join(lines)
