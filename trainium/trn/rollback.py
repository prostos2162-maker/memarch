"""Запобіжник-відкатник Instinct (Стефан 15.11, варіант А з memarch_jax/step.py) на рівні кроку, на хості.

Правило те саме: втрата кроку > rb_ratio × звичної (EMA rb_beta на картці-виді) після rb_warm кроків →
  ваги та інерція повертаються на стан ДО ПОПЕРЕДНЬОГО кроку, оновлення цього кроку не застосовується,
  наступний крок повторює батч попереднього кроку з кроком навчання × rb_lr;
  повтор сам відкату не запускає; один вид не відхиляється двічі поспіль (rb_cool).
На TPU для цього на чипі трималась копія ваг і батча (jnp.where поверх оновлення). Тут копія не потрібна: масиви JAX
незмінні, оновлення створює нові — «стан до попереднього кроку» це просто посилання на старі масиви (на ядрах лежить
одне зайве покоління ваг та інерції фішок; пам'яті вистачає, обчислень — нуль). Рішення приймається за втратою,
яку хост і так читає щокроку."""
import numpy as np


class Rollback:
    def __init__(self, icfg, n_cards):
        self.ratio, self.beta, self.lr_mul, self.warm = icfg.rb_ratio, icfg.rb_beta, icfg.rb_lr, icfg.rb_warm
        self.lema = np.zeros((n_cards,), np.float64)     # звична втрата на картці-виді
        self.cool = np.zeros((n_cards,), bool)
        self.snap = None                                 # частини стану ДО попереднього кроку (ваги, m, cs)
        self.batch = None                                # батч попереднього кроку
        self.rep = False                                 # наступний крок — повтор self.batch
        self.n_hits = 0
        self.box = None                                  # 06.12 (hunt1): MeshStep2._stefan_box (RST) — минуле Stefan теж відкочується
        self.past_in = None

    KEYS = ("layers", "routers")                         # + opt["fish"], opt["router"] (m, cs)

    def pick_batch(self, batch):
        """Батч для цього кроку: звичайний або повтор попереднього з меншим кроком. → (batch, is_repeat)."""
        self.past_in = self.box.get("past") if self.box is not None else None   # минуле ДО цього кроку
        if self.rep and self.batch is not None:
            b = dict(self.batch)
            b["lr"] = np.float32(float(np.asarray(b["lr"])) * self.lr_mul)
            return b, True
        return batch, False

    @staticmethod
    def _weights(state):
        w = {"layers": state["layers"], "routers": state["routers"],
             "fish": state["opt"]["fish"], "router": state["opt"]["router"]}
        if state.get("mix_u") is not None and "mixu" in state["opt"]:      # --mix_ctx (18.11): mix_u вчиться з фішками
            w["mix_u"], w["mixu"] = state["mix_u"], state["opt"]["mixu"]
        tr = state["opt"].get("trunk")
        if isinstance(tr, dict) and "dry_left" not in tr:     # 06.12 (hunt1): розморожений стовбур — ваги й інерція теж
            w["rest"], w["trunk"] = state["rest"], tr
        return w

    def after(self, state_in, state_out, batch, loss, card, step, was_repeat):
        """state_in — до цього кроку, state_out — після. → (стан для наступного кроку, hit)."""
        k = int(card)
        loss = float(loss)
        lk = float(self.lema[k])
        ok = (self.snap is not None) and (not was_repeat)
        hit = bool(ok and lk > 0 and loss > lk * self.ratio and step >= self.warm and not self.cool[k])
        self.lema[k] = (self.beta * lk + (1 - self.beta) * min(loss, lk * self.ratio)) if lk > 0 else loss
        if not was_repeat:
            self.cool[k] = hit
        if hit:
            w = self.snap
            nxt = dict(state_out, layers=w["layers"], routers=w["routers"],
                       opt=dict(state_in["opt"], fish=w["fish"], router=w["router"]))   # таблиці Instinct — до кроку
            if "mix_u" in w:
                nxt["mix_u"] = w["mix_u"]
                nxt["opt"]["mixu"] = w["mixu"]
            if "rest" in w:
                # без цього стовбур лишався ПІСЛЯ поганого кроку, а його m/cs — до кроку (розсинхрон ваг та інерції)
                nxt["rest"] = w["rest"]
                nxt["opt"]["trunk"] = w["trunk"]
            if self.box is not None and w.get("past") is not None:
                self.box["past"] = w["past"]
            self.rep = True                              # повторити батч попереднього кроку (self.batch не міняємо)
            self.n_hits += 1
        else:
            nxt = state_out
            self.rep = False
            self.batch = batch
        self.snap = self._weights(state_in)              # ваги до ЦЬОГО кроку — «до попереднього» для наступного
        self.snap["past"] = self.past_in
        return nxt, hit
