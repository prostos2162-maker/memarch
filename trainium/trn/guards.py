"""Сторожі тренування на trn2 (18.11). Чисті функції — перевірка на ПК: tests/test_guards.py.

  fall_check   fish_gain набору (типово eos і mix) падає n eval поспіль → причина зупинки (і питання до Стефана).
               На стенді r3 (повна модель, стовбур заморожено) після ~800 кроків з повторами даних fish_gain спершу
               зменшувався кілька eval поспіль, потім ставав мінусом — сторож ловить початок спаду.
  speed_check  середня швидкість останніх window кроків (після warm) < межі → причина зупинки."""


def fall_check(hist, sets=("eos", "mix"), n=2, eps=0.0, warm=0):
    """hist — список eval-словників у порядку кроків (поля «<набір>_fish_gain», «fish_steps»).
    → (причина, набір) або (None, None). Падіння = кожне з n останніх значень < попереднього − eps."""
    hist = [h for h in hist if h.get("fish_steps", 0) >= warm]
    for s in sets:
        k = s + "_fish_gain"
        v = [float(h[k]) for h in hist if h.get(k) is not None]
        if len(v) >= n + 1 and all(v[-j] < v[-j - 1] - eps for j in range(1, n + 1)):
            steps = [h.get("fish_steps") for h in hist if h.get(k) is not None][-n - 1:]
            return (f"fish_gain {s} падає {n} eval поспіль: "
                    + " → ".join(f"{x:+.4f}" for x in v[-n - 1:]) + f" (кроків фішок {steps})"), s
    return None, None


def speed_check(walls, toks, min_tok_s, warm, window):
    """walls — стінні часи кроків (с, без eval і кроків з таймінгом фаз). → (причина, середня ток/с) або (None, ·)."""
    if min_tok_s <= 0 or len(walls) < warm + window:
        return None, None
    avg = toks * window / sum(walls[-window:])
    if avg < min_tok_s:
        return f"швидкість {avg:,.0f} ток/с < {min_tok_s:,.0f}", avg
    return None, avg
