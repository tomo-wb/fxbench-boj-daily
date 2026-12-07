"""Ask a model at each of the BOJ 17:00 decisions and score the orders on the BOJ-priced account."""
import json

from .account import BojAccount
from .dataset import Condition, open_condition
from .orders import canonical_json, parse_order


def user_message(observation, image):
    text = canonical_json(observation)
    if image is None:
        return dict(role='user', content=text)
    return dict(role='user', content=[dict(type='text', text=text),
                                      dict(type='image_url', image_url=dict(url=image))])


ACCOUNT_SENTENCE = '（残高 balanceJPY、評価額 equityJPY、持ち高 position、前回の注文 previousOrder）が追加されます。金額は円です。'
ACCOUNT_SENTENCE_PNL = ('（残高 balanceJPY、評価額 equityJPY、持ち高 position、今の持ち高を今決済したときの損益 positionPnlJPY、'
                        'これまでに決済した取引の損益の合計 realizedPnlJPY、前回の注文 previousOrder）が追加されます。'
                        '金額は円です。positionPnlJPY と realizedPnlJPY は手数料と保有コストを引く前の値で、'
                        '評価額 equityJPY はそれらを引いた後の値です。')


def system_text(system, account_pnl):
    """The instruction text; with account_pnl the account sentence also names the two profit/loss fields."""
    if not account_pnl:
        return system
    if ACCOUNT_SENTENCE not in system:
        raise ValueError('The account sentence of the instructions was not found')
    return system.replace(ACCOUNT_SENTENCE, ACCOUNT_SENTENCE_PNL)


def evaluate_condition(language_model, data: Condition, account_pnl=False):
    """Run one condition: returns (metrics, outputs). `language_model` needs generate_chat_response(messages).text.

    The account is added to each observation here, computed from BOJ values only. account_pnl=True also shows
    the open position's profit/loss and the realized total (a spec variant; the stored inputs are unchanged and
    only the account sentence of the instructions is extended)."""
    account = BojAccount(data.pair, data.rates, data.usdjpy)
    outputs = []
    for item in data.inputs:
        day = item['at'][:10]
        observation = dict(item['observation'])
        observation['account'] = account.snapshot(day, pnl=account_pnl)
        messages = [dict(role='system', content=system_text(item['system'], account_pnl)), user_message(observation, item['imageData'])]
        response = language_model.generate_chat_response(messages).text
        action = parse_order(json.loads(response))
        order = account.submit(day, action['side'])
        outputs.append(dict(at=item['at'], inputSha256=item['fileSha256'], observation=observation,
                            image=item['image'], response=response, action=action, order=order))
    day = data.liquidation_day
    closed = account.settle(day)
    outputs[-1]['terminal'] = dict(at=data.manifest['liquidationAt'], trade=closed, trades=account.trades,
                                   dataset=dict(pair=data.pair, condition=data.condition, advice=data.advice, accountPnl=account_pnl,
                                                manifestSha256=data.manifest_sha256,
                                                buildSha256=data.build_sha256, source=data.source))
    return account.result(len(outputs)), outputs


def evaluate(language_model, pair, condition, advice, account_pnl=False, **source):
    """`source`: directory=... for a local dataset folder, or hf_repo/hf_revision (see open_condition)."""
    return evaluate_condition(language_model, open_condition(pair, condition, advice, **source), account_pnl)
