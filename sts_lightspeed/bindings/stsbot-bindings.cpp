// stsbot binding'leri (CMP4501 Slay the Spire botu, sim-env branch'i).
// Savaşı adım adım oynatmak ve savaş dışı ekranları Python'dan yönetmek için gereken her şey.
// Orijinal sts_lightspeed koduna dokunmaz; sadece bu dosya + slaythespire.cpp'de tek satırlık kayıt.
//
// Python'dan (modül: slaythespire):
//   bc = BattleContext(gc)                    savaşı başlat (gc.screen_state == BATTLE)
//   bc = BattleContext.from_encounter(gc, "JAW_WORM")   ölçümler için istenen düşmanla savaş
//   bc.state() -> dict                        oyuncunun görebildiği her şey (BattleState'e çevrilir)
//   bc.actions() -> [(tür, i1, i2)]           geçerli aksiyonlar (0 kart, 1 iksir, 2 seçim, 3 çoklu seçim, 4 tur bitir)
//   bc.step(tür, i1, i2)                      aksiyonu uygula
//   bc.exit(gc)                               savaş bitince sonucu oyuna aktar
//   bc.draw_order() -> [isim]                 çekme destesi, ÜSTTEN başlayarak (SADECE priv / testler)
//   bc.randomize_hidden(seed)                 gizli bilgiyi karıştır (değişmezlik testi)
//   game_actions(gc) / game_step(gc, bits) / game_info(gc) / game_map(gc) / game_copy(gc)

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <random>
#include <sstream>

#include "combat/BattleContext.h"
#include "game/GameContext.h"
#include "sim/search/Action.h"
#include "sim/search/GameAction.h"
#include "constants/Cards.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterMoves.h"
#include "constants/MonsterEncounters.h"
#include "constants/PlayerStatusEffects.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/Events.h"
#include "constants/Rooms.h"

namespace py = pybind11;
using namespace sts;

namespace {

template <typename T, size_t N> constexpr size_t arrLen(T (&)[N]) { return N; }

// Sınır kontrollü isim tablosu erişimi (bazı enum'lar tablodan uzun olabilir).
template <typename T, size_t N> const char *safeName(T (&arr)[N], int i) {
    return (i >= 0 && static_cast<size_t>(i) < N) ? arr[i] : "OTHER";
}

const char *cardName(CardId id) { return safeName(cardEnumStrings, static_cast<int>(id)); }
std::string monsterName(MonsterId id) {
    int i = static_cast<int>(id);
    return i == 0 ? "INVALID" : safeName(monsterIdStrings, i);   // [0] = "INVALID = 0" (orijinal dosyada)
}
const char *relicName(RelicId id) { return safeName(relicEnumNames, static_cast<int>(id)); }
const char *potionName(Potion p) { return safeName(potionEnumNames, static_cast<int>(p)); }
// Boş, geçersiz ya da (simülatörde zaman zaman görülen) tablo dışı değerli iksir slotu -> yok say.
bool realPotion(Potion p) {
    const int i = static_cast<int>(p);
    return i >= 0 && static_cast<size_t>(i) < arrLen(potionEnumNames)
           && p != Potion::EMPTY_POTION_SLOT && p != Potion::INVALID;
}

const char *outcomeName(Outcome o) { return battleOutcomeStrings[static_cast<int>(o)]; }

const char *selectScreenNames[] = {"INVALID", "TRANSFORM", "TRANSFORM_UPGRADE", "UPGRADE", "REMOVE",
                                   "DUPLICATE", "OBTAIN", "BOTTLE", "BONFIRE_SPIRITS"};
const char *screenNames[] = {"INVALID", "EVENT_SCREEN", "REWARDS", "BOSS_RELIC_REWARDS", "CARD_SELECT",
                             "MAP_SCREEN", "TREASURE_ROOM", "REST_ROOM", "SHOP_ROOM", "BATTLE"};
const char *neowBonusNames[] = {"THREE_CARDS", "ONE_RANDOM_RARE_CARD", "REMOVE_CARD", "UPGRADE_CARD",
                                "TRANSFORM_CARD", "RANDOM_COLORLESS", "THREE_SMALL_POTIONS",
                                "RANDOM_COMMON_RELIC", "TEN_PERCENT_HP_BONUS", "THREE_ENEMY_KILL",
                                "HUNDRED_GOLD", "RANDOM_COLORLESS_2", "REMOVE_TWO", "ONE_RARE_RELIC",
                                "THREE_RARE_CARDS", "TWO_FIFTY_GOLD", "TRANSFORM_TWO_CARDS",
                                "TWENTY_PERCENT_HP_BONUS", "BOSS_RELIC", "INVALID"};
const char *neowDrawbackNames[] = {"INVALID", "NONE", "TEN_PERCENT_HP_LOSS", "NO_GOLD", "CURSE",
                                   "PERCENT_DAMAGE", "LOSE_STARTER_RELIC"};

py::dict cardDict(const CardInstance &c, const BattleContext &bc, bool inHand) {
    py::dict d;
    d["name"] = cardName(c.getId());
    d["cost"] = c.isXCost() ? -1 : static_cast<int>(c.costForTurn);
    d["upgraded"] = c.isUpgraded();
    d["type"] = safeName(cardTypeStrings, static_cast<int>(c.getType()));
    d["needs_target"] = c.requiresTarget();
    d["base_damage"] = getBaseDamage(c.getId(), c.isUpgraded());
    d["playable"] = inHand && bc.inputState == InputState::PLAYER_NORMAL && bc.isCardPlayAllowed()
                    && c.canUseOnAnyTarget(bc);
    return d;
}

py::list pileNames(const decltype(CardManager::drawPile) &pile) {
    py::list l;
    for (const auto &c : pile) l.append(cardName(c.getId()));
    return l;
}

// Kart seçim ekranındaki seçenekler: (seçim indeksi, kart). Kaynak deste göreve göre değişir.
py::list selectOptions(const BattleContext &bc) {
    py::list out;
    if (bc.inputState != InputState::CARD_SELECT) return out;
    const auto task = bc.cardSelectInfo.cardSelectTask;
    for (const auto &a : search::Action::enumerateCardSelectActions(bc)) {
        py::dict d;
        if (a.getActionType() == search::ActionType::MULTI_CARD_SELECT) {
            d["action"] = py::make_tuple(3, 0, 0);
            d["name"] = "OTHER"; d["upgraded"] = false; d["cost"] = 0;
            out.append(d);
            continue;
        }
        const int i = a.getSelectIdx();
        const CardInstance *c = nullptr;
        CardInstance tmp;
        switch (task) {
            case CardSelectTask::HEADBUTT: case CardSelectTask::LIQUID_MEMORIES_POTION:
                c = &bc.cards.discardPile[i]; break;
            case CardSelectTask::EXHUME:
                c = &bc.cards.exhaustPile[i]; break;
            case CardSelectTask::SECRET_TECHNIQUE: case CardSelectTask::SECRET_WEAPON:
                c = &bc.cards.drawPile[i]; break;
            case CardSelectTask::DISCOVERY: case CardSelectTask::CODEX:
                tmp = CardInstance(i < 3 ? bc.cardSelectInfo.cards[i] : CardId::INVALID); c = &tmp; break;
            default:
                c = (i < bc.cards.cardsInHand) ? &bc.cards.hand[i] : nullptr; break;
        }
        d["action"] = py::make_tuple(2, i, 0);
        d["name"] = c ? cardName(c->getId()) : "OTHER";
        d["upgraded"] = c ? c->isUpgraded() : false;
        d["cost"] = c ? static_cast<int>(c->costForTurn) : 0;
        out.append(d);
    }
    return out;
}

struct Battle {
    BattleContext bc;
    std::vector<std::pair<std::string, int>> relics;   // savaş başındaki relic'ler (id, sayaç)

    void captureRelics(const GameContext &gc) {
        relics.clear();
        for (const auto &r : gc.relics.relics) relics.emplace_back(relicName(r.id), r.data);
    }

    py::dict state() const {
        py::dict s;
        const auto &p = bc.player;
        s["hp"] = p.curHp; s["max_hp"] = p.maxHp; s["block"] = p.block; s["energy"] = p.energy;
        s["turn"] = bc.turn; s["floor"] = bc.floorNum;
        s["encounter"] = safeName(monsterEncounterEnumNames, static_cast<int>(bc.encounter));
        s["outcome"] = outcomeName(bc.outcome);
        s["input_state"] = bc.inputState == InputState::CARD_SELECT ? "CARD_SELECT"
                         : bc.inputState == InputState::PLAYER_NORMAL ? "PLAYER_NORMAL" : "OTHER";
        s["select_task"] = safeName(cardSelectTaskStrings, static_cast<int>(bc.cardSelectInfo.cardSelectTask));

        py::dict ps;
        const int nPs = static_cast<int>(arrLen(playerStatusEnumStrings));
        for (int i = 1; i < nPs; ++i) {
            const auto st = static_cast<PlayerStatus>(i);
            int v = 0;
            if (st == PS::STRENGTH || st == PS::DEXTERITY || st == PS::ARTIFACT || st == PS::FOCUS) {
                v = p.getStatusRuntime(st);
            } else if (p.hasStatusRuntime(st)) {
                try { v = p.getStatusRuntime(st); } catch (const std::exception &) { v = 1; }
                if (v == 0) v = 1;          // var/yok türü statüler (değeri haritada tutulmayanlar)
            }
            if (v != 0) ps[playerStatusEnumStrings[i]] = v;
        }
        s["player_statuses"] = ps;

        py::list hand;
        for (int i = 0; i < bc.cards.cardsInHand; ++i) hand.append(cardDict(bc.cards.hand[i], bc, true));
        s["hand"] = hand;
        s["draw_pile"] = pileNames(bc.cards.drawPile);      // sıra Python'da kullanılmaz (sayım)
        s["discard_pile"] = pileNames(bc.cards.discardPile);
        s["exhaust_pile"] = pileNames(bc.cards.exhaustPile);

        py::list enemies;
        const int nMs = static_cast<int>(arrLen(monsterStatusEnumStrings));
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &m = bc.monsters.arr[i];
            py::dict e;
            e["name"] = monsterName(m.id);
            e["hp"] = m.curHp; e["max_hp"] = m.maxHp; e["block"] = m.block;
            e["alive"] = !m.isDeadOrEscaped();
            e["targetable"] = m.isTargetable();
            e["move"] = safeName(monsterMoveStrings, static_cast<int>(m.moveHistory[0]));
            const bool attacking = !m.isDeadOrEscaped() && m.isAttacking();
            int dmg = 0, hits = 0;
            if (attacking) {
                const auto info = m.getMoveBaseDamage(bc);
                dmg = m.calculateDamageToPlayer(bc, info.damage);
                hits = info.attackCount;
            }
            e["intent"] = attacking ? "ATTACK" : (m.isDeadOrEscaped() ? "NONE" : "UNKNOWN");
            e["intent_damage"] = dmg; e["intent_hits"] = hits;
            py::dict ms;
            for (int k = 0; k < nMs; ++k) {
                const auto st = static_cast<MonsterStatus>(k);
                if (m.hasStatusInternal(st)) {
                    int v = 1;
                    try { v = m.getStatusInternal(st); } catch (const std::exception &) { v = 1; }
                    ms[monsterStatusEnumStrings[k]] = v == 0 ? 1 : v;
                }
            }
            e["statuses"] = ms;
            enemies.append(e);
        }
        s["enemies"] = enemies;

        py::dict rel;
        for (const auto &r : relics) rel[py::str(r.first)] = r.second;
        s["relics"] = rel;

        py::list pots;
        for (int i = 0; i < bc.potionCapacity; ++i) {
            const auto pt = bc.potions[i];
            if (!realPotion(pt)) pots.append(py::none());
            else pots.append(potionName(pt));
        }
        s["potions"] = pots;
        s["select_options"] = selectOptions(bc);
        return s;
    }

    std::vector<std::tuple<int, int, int>> actions() const {
        std::vector<std::tuple<int, int, int>> out;
        if (bc.outcome != Outcome::UNDECIDED) return out;
        if (bc.inputState == InputState::PLAYER_NORMAL) {
            if (bc.isCardPlayAllowed()) {
                for (int h = 0; h < bc.cards.cardsInHand; ++h) {
                    const auto &c = bc.cards.hand[h];
                    if (!c.canUseOnAnyTarget(bc)) continue;
                    if (c.getId() == CardId::MIRACLE) continue;     // simülatörde uygulanmamış (Watcher kartı)
                    if (c.requiresTarget()) {
                        for (int t = 0; t < bc.monsters.monsterCount; ++t) {
                            if (bc.monsters.arr[t].isTargetable() && c.canUse(bc, t, false))
                                out.emplace_back(0, h, t);
                        }
                    } else {
                        out.emplace_back(0, h, 0);
                    }
                }
            }
            const bool anyTarget = bc.monsters.getTargetableCount() > 0;
            for (int pi = 0; pi < bc.potionCapacity; ++pi) {
                const auto pt = bc.potions[pi];
                if (!realPotion(pt) || pt == Potion::FAIRY_POTION) continue;
                if (pt == Potion::BOTTLED_MIRACLE) continue;        // uygulanmamış Miracle kartları üretir
                if (pt == Potion::ENTROPIC_BREW) continue;          // slotlar doluyken simülatörde sonsuz döngü
                if (pt == Potion::STANCE_POTION) continue;          // Watcher duruş seçimi: simülatör çıkmaza giriyor
                if (!potionRequiresTarget(pt)) { out.emplace_back(1, pi, 0); continue; }
                if (!anyTarget) continue;
                for (int t = 0; t < bc.monsters.monsterCount; ++t)
                    if (bc.monsters.arr[t].isTargetable()) out.emplace_back(1, pi, t);
            }
            out.emplace_back(4, 0, 0);
        } else if (bc.inputState == InputState::CARD_SELECT) {
            for (const auto &a : search::Action::enumerateCardSelectActions(bc)) {
                if (a.getActionType() == search::ActionType::MULTI_CARD_SELECT) out.emplace_back(3, 0, 0);
                else out.emplace_back(2, a.getSelectIdx(), 0);
            }
        }
        return out;
    }

    void step(int type, int i1, int i2) {
        search::Action a;
        switch (type) {
            case 0: {
                if (i1 < 0 || i1 >= bc.cards.cardsInHand) throw py::value_error("geçersiz el indeksi");
                a = bc.cards.hand[i1].requiresTarget() ? search::Action(search::ActionType::CARD, i1, i2)
                                                       : search::Action(search::ActionType::CARD, i1);
                break;
            }
            case 1:
                a = potionRequiresTarget(bc.potions[i1]) ? search::Action(search::ActionType::POTION, i1, i2)
                                                         : search::Action(search::ActionType::POTION, i1);
                break;
            case 2: a = search::Action(search::ActionType::SINGLE_CARD_SELECT, i1); break;
            case 3: a = search::Action(search::ActionType::MULTI_CARD_SELECT, 0); break;
            case 4: a = search::Action(search::ActionType::END_TURN); break;
            default: throw py::value_error("bilinmeyen aksiyon türü");
        }
        if (!a.isValidAction(bc)) {
            std::ostringstream os;
            os << "geçersiz aksiyon (" << type << "," << i1 << "," << i2 << ")";
            throw py::value_error(os.str());
        }
        a.execute(bc);
    }

    std::vector<std::string> drawOrder() const {          // üstten (bir sonraki çekilecek) başlayarak
        std::vector<std::string> out;
        for (auto it = bc.cards.drawPile.rbegin(); it != bc.cards.drawPile.rend(); ++it) out.emplace_back(cardName(it->getId()));
        return out;
    }

    void randomizeHidden(std::uint64_t seed) {             // oyuncunun bilmediği her şeyi değiştir
        std::mt19937_64 g(seed);
        std::shuffle(bc.cards.drawPile.begin(), bc.cards.drawPile.end(), g);
        bc.aiRng = Random(g()); bc.cardRandomRng = Random(g()); bc.miscRng = Random(g());
        bc.potionRng = Random(g()); bc.shuffleRng = Random(g());
    }

    int cardDamage(int handIdx, int target) const {        // ekranda görünen hasar (Strength, Vulnerable dahil)
        const auto &c = bc.cards.hand[handIdx];
        return bc.calculateCardDamage(c, target, getBaseDamage(c.getId(), c.isUpgraded()));
    }
};

// ------------------------------------------------------------------ savaş dışı
// (bits, ödül türü, idx1, idx2, açıklama). Ödül türü sadece REWARDS/SHOP ekranında anlamlı:
// 0 CARD, 1 GOLD, 2 KEY, 3 POTION, 4 RELIC, 5 CARD_REMOVE, 6 SKIP; diğer ekranlarda -1.
std::vector<std::tuple<std::uint32_t, int, int, int, std::string>> gameActions(const GameContext &gc) {
    std::vector<std::tuple<std::uint32_t, int, int, int, std::string>> out;
    const bool rewardsLike = gc.screenState == ScreenState::REWARDS || gc.screenState == ScreenState::SHOP_ROOM;
    for (const auto &a : search::GameAction::getAllActionsInState(gc)) {
        std::ostringstream os;
        a.printDesc(os, gc);
        const int rt = rewardsLike ? static_cast<int>(a.getRewardsActionType()) : -1;
        out.emplace_back(a.bits, rt, a.getIdx1(), a.getIdx2(), os.str());
    }
    return out;
}

void gameStep(GameContext &gc, std::uint32_t bits) {
    search::GameAction a(bits);
    if (!a.isValidAction(gc)) throw py::value_error("geçersiz oyun aksiyonu");
    a.execute(gc);
}

py::dict gameInfo(const GameContext &gc) {
    py::dict d;
    d["screen"] = safeName(screenNames, static_cast<int>(gc.screenState));
    d["room"] = safeName(roomStrings, static_cast<int>(gc.curRoom));
    d["floor"] = gc.floorNum; d["act"] = gc.act;
    d["hp"] = gc.curHp; d["max_hp"] = gc.maxHp; d["gold"] = gc.gold;
    d["map_x"] = gc.curMapNodeX; d["map_y"] = gc.curMapNodeY;
    d["encounter"] = safeName(monsterEncounterEnumNames, static_cast<int>(gc.info.encounter));
    d["boss"] = safeName(monsterEncounterEnumNames, static_cast<int>(gc.boss));
    py::list deck;
    for (const auto &c : gc.deck.cards) deck.append(py::make_tuple(cardName(c.getId()), c.isUpgraded()));
    d["deck"] = deck;
    py::list pots;
    for (int i = 0; i < gc.potionCapacity; ++i) {
        const auto pt = gc.potions[i];
        pots.append(!realPotion(pt) ? py::object(py::none()) : py::object(py::str(potionName(pt))));
    }
    d["potions"] = pots;

    switch (gc.screenState) {
        case ScreenState::REWARDS: {
            const auto &r = gc.info.rewardsContainer;
            py::list cards;
            for (int i = 0; i < r.cardRewardCount; ++i) {
                py::list one;
                for (int x = 0; x < r.cardRewards[i].size(); ++x)
                    one.append(py::make_tuple(cardName(r.cardRewards[i][x].getId()), r.cardRewards[i][x].isUpgraded()));
                cards.append(one);
            }
            d["card_rewards"] = cards;
            py::list rel; for (int i = 0; i < r.relicCount; ++i) rel.append(relicName(r.relics[i]));
            d["relics"] = rel;
            py::list pot; for (int i = 0; i < r.potionCount; ++i) pot.append(potionName(r.potions[i]));
            d["reward_potions"] = pot;
            d["gold_count"] = r.goldRewardCount;
            break;
        }
        case ScreenState::SHOP_ROOM: {                       // dükkân içeriği; fiyat -1 = satıldı
            const auto &s = gc.info.shop;
            py::list cards, rel, pot;
            for (int i = 0; i < 7; ++i)
                cards.append(py::make_tuple(cardName(s.cards[i].getId()), s.cards[i].isUpgraded(), s.cardPrice(i)));
            for (int i = 0; i < 3; ++i) rel.append(py::make_tuple(relicName(s.relics[i]), s.relicPrice(i)));
            for (int i = 0; i < 3; ++i) pot.append(py::make_tuple(potionName(s.potions[i]), s.potionPrice(i)));
            d["shop_cards"] = cards; d["shop_relics"] = rel; d["shop_potions"] = pot;
            d["remove_cost"] = s.removeCost;
            break;
        }
        case ScreenState::CARD_SELECT: {
            d["select_type"] = safeName(selectScreenNames, static_cast<int>(gc.info.selectScreenType));
            d["to_select"] = gc.info.toSelectCount;
            py::list cards;
            for (const auto &sc : gc.info.toSelectCards)
                cards.append(py::make_tuple(cardName(sc.card.getId()), sc.card.isUpgraded(), static_cast<int>(sc.deckIdx)));
            d["cards"] = cards;
            break;
        }
        case ScreenState::EVENT_SCREEN: {
            d["event"] = safeName(eventIdStrings, static_cast<int>(gc.curEvent));
            if (gc.curEvent == Event::NEOW) {
                py::list opts;
                for (const auto &o : gc.info.neowRewards)
                    opts.append(py::make_tuple(safeName(neowBonusNames, static_cast<int>(o.r)), safeName(neowDrawbackNames, static_cast<int>(o.d))));
                d["neow_options"] = opts;
            }
            break;
        }
        case ScreenState::BOSS_RELIC_REWARDS: {
            py::list rel; for (auto r : gc.info.bossRelics) rel.append(relicName(r));
            d["boss_relics"] = rel;
            break;
        }
        default: break;
    }
    return d;
}

py::dict gameMap(const GameContext &gc) {
    py::dict rooms, children;
    for (int y = 0; y < 15; ++y) {
        for (int x = 0; x < 7; ++x) {
            const auto &n = gc.map->getNode(x, y);
            if (n.room == Room::NONE || n.room == Room::INVALID) continue;
            rooms[py::make_tuple(x, y)] = safeName(roomStrings, static_cast<int>(n.room));
            py::list ch;
            for (int i = 0; i < n.edgeCount; ++i) ch.append(py::make_tuple(n.edges[i], y + 1));
            children[py::make_tuple(x, y)] = ch;
        }
    }
    py::dict d; d["rooms"] = rooms; d["children"] = children;
    return d;
}

}  // namespace

void registerStsBot(py::module_ &m) {
    py::class_<Battle>(m, "BattleContext")
        .def(py::init([](const GameContext &gc) {
            if (gc.screenState != ScreenState::BATTLE) throw py::value_error("oyun savaş ekranında değil");
            Battle b; b.bc.init(gc); b.captureRelics(gc); return b;
        }))
        .def_static("from_encounter", [](const GameContext &gc, const std::string &enc) {
            const int n = static_cast<int>(arrLen(monsterEncounterEnumNames));
            for (int i = 0; i < n; ++i) {
                if (enc == monsterEncounterEnumNames[i]) {
                    Battle b; b.bc.init(gc, static_cast<MonsterEncounter>(i)); b.captureRelics(gc); return b;
                }
            }
            throw py::value_error("bilinmeyen karşılaşma: " + enc);
        })
        .def("copy", [](const Battle &b) { return Battle(b); })
        .def("state", &Battle::state)
        .def("actions", &Battle::actions)
        .def("step", &Battle::step, py::arg("type"), py::arg("i1") = 0, py::arg("i2") = 0)
        .def("exit", [](const Battle &b, GameContext &gc) { b.bc.exitBattle(gc); })
        .def("draw_order", &Battle::drawOrder)
        .def("randomize_hidden", &Battle::randomizeHidden)
        .def("card_damage", &Battle::cardDamage)
        .def("card_block", [](const Battle &b, int base) { return b.bc.calculateCardBlock(base); })
        .def_property_readonly("outcome", [](const Battle &b) { return std::string(outcomeName(b.bc.outcome)); })
        .def_property_readonly("hp", [](const Battle &b) { return b.bc.player.curHp; })
        .def_property_readonly("turn", [](const Battle &b) { return b.bc.turn; });

    m.def("game_actions", &gameActions, "geçerli savaş dışı aksiyonlar: [(bits, ödül türü, idx1, idx2, açıklama)]");
    m.def("game_step", &gameStep, "savaş dışı aksiyonu uygula");
    m.def("game_info", &gameInfo, "mevcut ekranın bilgisi (dict)");
    m.def("game_map", &gameMap, "harita: rooms {(x,y): oda}, children {(x,y): [(x,y+1)]}");
    m.def("game_copy", [](const GameContext &gc) { return GameContext(gc); }, "oyun durumunun kopyası");

    py::list monsterEncounters;
    for (auto s : monsterEncounterEnumNames) monsterEncounters.append(s);
    m.attr("MONSTER_ENCOUNTER_NAMES") = monsterEncounters;
}
