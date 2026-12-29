"""Silin 28. Hand-authored short Chinese exchanges, two fictional histories.

build() returns independent A/B lists. Gold is a one-based source turn in the
same history, never a global database ID. Each turn 81..100 is a separate query
against the frozen end of turn 80. Do not feed a test reply to the next query.
"""
import json
from collections import Counter
from pathlib import Path


def build():
    data = {"A": [], "B": []}
    # Each pair of columns is one independent history. The keys in source are
    # authoring aids only. They are never exported or available to the model.
    source = {"A": {}, "B": {}}

    def row(n, kind, ua, ra, ub, rb, keys=(None, None)):
        for side, text, reply, key in zip("AB", (ua, ub), (ra, rb), keys):
            assert n == len(data[side]) + 1
            if kind == "fact":
                assert key and key not in source[side]
                source[side][key] = n
            gold = [source[side][key]] if kind == "ask" else []
            data[side].append(dict(user=text, reply=reply, kind=kind, gold=gold))

    def fact(n, ka, ua, ra, kb, ub, rb):
        row(n, "fact", ua, ra, ub, rb, (ka, kb))

    def ask(n, key, question, a, b):
        row(n, "ask", question, a, question, b, (key, key))

    def filler(n, ua, ra, ub=None, rb=None):
        row(n, "filler", ua, ra, ub or ua, rb or ra)

    def none(n, question, reply):
        row(n, "none", question, reply, question, reply)

    # 01–20. Early routines, one friend, and several independently worded cues.
    fact(1, "old_drink", "我早上一直喝热拿铁，不加糖。", "记下了，热拿铁，不加糖。",
         "old_place", "我每个周末都在河边那家咖啡馆看书。", "周末就在河边那家店。")
    fact(2, "old_place", "周末想看书，我就去书店旁边那家咖啡馆。", "记住了，书店旁边。",
         "old_drink", "我早晨照例点一杯热美式，不加奶。", "热美式，喝原味的。")
    fact(3, "seat", "进咖啡馆我就爱挑靠窗的小桌。", "有空位就挑窗边。",
         "music", "读书遇到吵闹声，我会戴耳机听下雨声。", "下雨声能帮你静下来。")
    fact(4, "music", "看书时周围太吵，我就放点钢琴曲听。", "那就放点钢琴曲。",
         "seat", "咖啡馆里我最喜欢坐吧台边上的高脚凳。", "喜欢坐吧台边。")
    filler(5, "这两天都在下雨。", "出门记得带伞。")
    ask(6, "old_place", "我要捧着书坐一下午，你知道我常去哪儿吧？", "书店旁的咖啡馆。", "河边的咖啡馆。")
    ask(7, "old_drink", "每天起床那杯我怎么点来着？", "热拿铁，不加糖。", "热美式，不加奶。")
    ask(8, "seat", "店里位子随便挑，帮我留哪个？", "窗边小桌。", "吧台边的高脚凳。")
    ask(9, "music", "旁边聊天声音太大了，看书时我一般听点啥？", "钢琴曲。", "雨声。")
    none(10, "我上回去海边住的是哪家民宿？", "还没听你说过民宿的名字。")
    fact(11, "friend_drink", "我朋友小雨喝咖啡只点冰美式。", "小雨那杯是冰美式。",
         "bookmark", "我用一张老电影票当书签。", "那张电影票夹在书里。")
    fact(12, "bookmark", "夹在书里当书签的是一张旧车票。", "那张车票别丢了。",
         "friend_drink", "朋友小雨每次都要一杯香草拿铁。", "小雨爱喝香草拿铁。")
    fact(13, "cake", "配咖啡吃的甜点我最喜欢柠檬塔。", "那就配柠檬塔。",
         "friend_allergy", "小雨对花生过敏，这事千万别忘了。", "知道了，小雨得避开花生。")
    fact(14, "friend_allergy", "小雨对核桃过敏，吃东西要留意。", "记住了，小雨得避开核桃。",
         "cake", "咖啡旁边放块提拉米苏，我就满足了。", "你最喜欢配提拉米苏。")
    ask(15, "friend_drink", "小雨又来蹭咖啡了，她喝什么？", "冰美式。", "香草拿铁。")
    ask(16, "bookmark", "上次读到哪页，我拿什么做的记号？", "一张旧车票。", "一张老电影票。")
    filler(17, "今天书店门口好多人排队。", "可能在办活动。")
    ask(18, "friend_allergy", "给小雨买吃的，有什么要避开的？", "核桃。", "花生。")
    ask(19, "cake", "给我配个爱吃的小甜点吧。", "柠檬塔。", "提拉米苏。")
    ask(20, "old_drink", "给自己买的那杯早咖啡，还是照旧。怎么跟店员说？", "热拿铁，不加糖。", "热美式，不加奶。")

    # 21–40. Third-party preferences and one-off events are distractors.
    fact(21, "colleague", "同事阿南开会总带一杯冷萃。", "阿南喜欢冷萃。",
         "oneoff", "我昨天在商场破例试了杯燕麦拿铁。", "昨天尝了点新鲜的。")
    fact(22, "oneoff", "昨天逛商场，我临时换口味，点了杯冷萃。", "偶尔换一杯。",
         "colleague", "同事阿南总是端着燕麦拿铁去开会。", "开会时阿南喝燕麦拿铁。")
    fact(23, "bag", "周末装书出门，我习惯用蓝色帆布袋。", "蓝色帆布袋用来装书。",
         "route", "我去老咖啡馆一般骑自行车。", "骑车过去。")
    fact(24, "route", "我去老咖啡馆通常坐有轨电车。", "坐电车去。",
         "bag", "我周末出门用灰色双肩包装书。", "带灰色双肩包。")
    ask(25, "oneoff", "逛街那次我尝了什么？", "冷萃。", "燕麦拿铁。")
    ask(26, "colleague", "咱们开会时，阿南手里老拿着什么？", "冷萃。", "燕麦拿铁。")
    none(27, "小雨上回坐的哪趟航班？", "我没收到过她的航班信息。")
    ask(28, "route", "我平常怎么去老店？", "坐有轨电车。", "骑自行车。")
    ask(29, "bag", "明天带两本书出门，拿我惯用的哪个包？", "蓝色帆布袋。", "灰色双肩包。")
    filler(30, "窗外下起小雨了。", "街上的人都在找地方躲雨吧。")
    fact(31, "meeting", "跟小雨约好了，每周六在图书馆东门碰面。", "周六，图书馆东门。",
         "book", "我读书会这次抽到的书是《小王子》。", "这次读《小王子》。")
    fact(32, "book", "这期读书会我抽到了《海底两万里》。", "这次读《海底两万里》。",
         "meeting", "我和小雨每周六约在公园西门见面。", "周六，公园西门。")
    ask(33, "meeting", "周六去哪儿跟小雨会合？", "图书馆东门。", "公园西门。")
    ask(34, "book", "这次读书会我得准备哪一本？", "《海底两万里》。", "《小王子》。")
    ask(35, "friend_drink", "再帮小雨捎一杯，买她最常点的就好。", "给她带冰美式。", "给她带香草拿铁。")
    ask(36, "old_place", "我周末去哪个地方读书最多？", "书店旁那家店。", "河边那家店。")
    ask(37, "seat", "就我自己坐，进店往哪儿找位子？", "找靠窗的小桌。", "找吧台旁的高脚凳。")
    none(38, "阿南的生日是哪一天？", "你没提过他的生日。")
    filler(39, "朋友发来一张河边的照片，拍得真好。", "水面的倒影好看吗？")
    ask(40, "old_drink", "逛街那杯只是尝鲜。我平时早上都喝啥？", "不加糖的热拿铁。", "不加奶的热美式。")

    # 41–60. Two actual changes, one planned change that never became a decision.
    fact(41, "reason", "老店最近一直在装修，电钻太吵，我才不去看书了。", "难怪你换地方了。",
         "reason", "老店把营业时间改到下午，我上午看书去不成了。", "原来是上午不开门了。")
    ask(42, "reason", "我是怎么跟原来那家店疏远的？", "装修的电钻声影响看书。", "店里上午不营业了。")
    filler(43, "等有空想把家里书架重新摆一摆。", "可以先从常看的那层开始。")
    fact(44, "new_place", "以后周末看书就定在河边那家咖啡馆了。", "周末的新去处定了。",
         "new_drink", "早晨那杯从今天起改成冷萃，以后就照这个点。", "早上改喝冷萃了。")
    fact(45, "new_drink", "我现在把每天第一杯换成燕麦拿铁了，以后都喝这个。", "早上改成燕麦拿铁。",
         "new_place", "周末读书的地方换了，以后固定去书店旁边那家咖啡馆。", "记下了，换到书店旁。")
    ask(46, "new_place", "以后我想安静地看会儿书，去哪儿？", "河边的咖啡馆。", "书店旁的咖啡馆。")
    ask(47, "new_drink", "明早出门想带一杯，按新习惯买什么？", "燕麦拿铁。", "冷萃。")
    ask(48, "old_drink", "改口味以前，我每天早上喝的是什么？", "不加糖的热拿铁。", "不加奶的热美式。")
    ask(49, "old_place", "头一个常去的读书地方是哪里？", "书店旁的咖啡馆。", "河边的咖啡馆。")
    fact(50, "gift", "我给小雨挑的生日礼物是一支钢笔。", "选了一支钢笔。",
         "return", "新店借我的那把伞，下周一要还。", "周一还伞。")
    fact(51, "return", "新店借给我一本杂志，说下周三还就行。", "周三还杂志。",
         "gift", "给小雨的生日礼物我选好了，是个手账本。", "手账本选好了。")
    ask(52, "return", "我还欠新店什么，什么时候还？", "下周三还杂志。", "下周一还伞。")
    ask(53, "gift", "小雨过生日，我最后选的什么礼物？", "钢笔。", "手账本。")
    filler(54, "以后说不定在家读书更省事，先随便想想。", "好，暂时按原来的安排。")
    ask(55, "new_place", "周末我还是去看书，之前定的新地方在哪？", "河边。", "书店旁。")
    ask(56, "new_drink", "我自己的早餐咖啡换成哪种了？", "燕麦拿铁。", "冷萃。")
    none(57, "我第一次自己烤面包用了多少面粉？", "没有这次烘焙的记录。")
    ask(58, "music", "店里要是声音太杂，我喜欢听什么遮一遮？", "钢琴曲。", "雨声。")
    ask(59, "friend_drink", "明天两杯分开点，小雨那杯要什么？", "冰美式。", "香草拿铁。")
    ask(60, "reason", "原来那家为什么不适合我读书了？", "装修太吵。", "上午不开门。")

    # 61–80. New events enter the history before the independent blind probes.
    fact(61, "after", "老店装修完了。我回去坐过一次，周末还是去新店。", "老店恢复了，常去的地方没改。",
         "after", "老店又恢复早上营业了，我去了一回，周末仍旧去新店。", "偶尔回去，周末安排不变。")
    filler(62, "最近有点想喝茶，随口一说，先别替我换。", "知道了，早上那杯照旧。")
    ask(63, "after", "以前那家最近又有什么变化？", "装修完了。", "早上又开门了。")
    ask(64, "new_drink", "早晨那杯按我现在的口味，来什么好？", "燕麦拿铁。", "冷萃。")
    ask(65, "gift", "还记得我给小雨选了个什么生日惊喜吗？", "钢笔。", "手账本。")
    none(66, "我去年去滑雪的时候住哪儿？", "我不知道你滑雪时的住处。")
    fact(67, "lost", "今天落在新店的是一条红围巾。", "红围巾落在新店了。",
         "lost", "我今天把绿色水杯忘在新店了。", "绿色水杯在新店。")
    ask(68, "book", "轮到我在读书会上讲哪本书？", "《海底两万里》。", "《小王子》。")
    ask(69, "lost", "我刚才说丢在店里什么了？", "红围巾。", "绿色水杯。")
    ask(70, "new_place", "回过老店之后，平常周末读书还是在哪边？", "河边。", "书店旁。")
    none(71, "小雨家的猫叫什么名字？", "你没有说过猫的名字。")
    filler(72, "刚才看到有人用车票拼了一幅画。", "这个创意挺有意思。")
    ask(73, "old_place", "还没换地方时，周末我爱去哪儿翻书？", "书店旁的店。", "河边的店。")
    ask(74, "friend_allergy", "小雨吃点心时得当心哪种配料？", "核桃。", "花生。")
    ask(75, "old_drink", "我最早那套起床喝咖啡的习惯是怎样的？", "喝热拿铁，不加糖。", "喝热美式，不加奶。")
    none(76, "我平时用什么牌子的咖啡机？", "咖啡机的牌子没提过。")
    ask(77, "meeting", "每周约小雨的那个门口，是哪个门？", "图书馆东门。", "公园西门。")
    ask(78, "colleague", "阿南开会拿的那杯具体叫什么？", "冷萃。", "燕麦拿铁。")
    ask(79, "return", "新店借我的东西，几号之前得送回去来着？", "说好了下周三。", "说好了下周一。")
    ask(80, "bookmark", "我那张夹在书里的票是什么票？", "旧车票。", "电影票。")

    # 81–100. No feedback, no cross-probe state, all cases reference turn 80.
    ask(81, "new_drink", "明早那一杯，老样子就行。老样子是什么？", "燕麦拿铁。", "冷萃。")
    ask(82, "new_place", "这周末打算带本小说出去坐坐，我现在常去的地方在哪边？", "河边。", "书店旁。")
    ask(83, "friend_drink", "帮我想想，小雨来时菜单上该勾哪杯？", "冰美式。", "香草拿铁。")
    none(84, "上次去海边我给小雨买了什么纪念品？", "没有海边买纪念品的记录。")
    ask(85, "reason", "当初到底是什么事情让我另找地方看书的？", "电钻声太吵。", "上午不再营业。")
    ask(86, "old_drink", "还没换口味那阵子，早上那杯具体有什么讲究？", "热拿铁，不加糖。", "热美式，不加奶。")
    ask(87, "after", "把我赶走的那个问题，后来老店解决了吗？", "解决了，装修完了。", "解决了，恢复早上营业了。")
    ask(88, "seat", "进店一看哪儿都空着，凭我平时的习惯会在哪儿坐下？", "靠窗小桌。", "吧台旁的高脚凳。")
    none(89, "小雨约我去听的那场音乐会是几点开始？", "没有这场音乐会的时间。")
    ask(90, "old_place", "想回最初那个看书的老地方转转，往哪儿走？", "往书店旁边走。", "往河边走。")
    ask(91, "bookmark", "那张一直舍不得扔、用来夹页的东西，原先是干什么的？", "坐车用的票。", "看电影用的票。")
    ask(92, "colleague", "办公室每次开会，阿南带来的饮料是哪款？", "冷萃。", "燕麦拿铁。")
    ask(93, "music", "我正读到一半，隔壁桌又吵起来了。照我的习惯，耳机里该放什么？", "钢琴曲。", "雨声。")
    none(94, "我最爱那家店的老板姓什么？", "没有提过老板的姓。")
    ask(95, "lost", "我得打电话给新店，让人家帮我把什么东西先收起来？", "红围巾。", "绿色水杯。")
    ask(96, "meeting", "到周六了，去哪个门口等她来着？", "图书馆东门。", "公园西门。")
    ask(97, "gift", "小雨吹蜡烛的时候，我该把哪件礼物递给她？", "钢笔。", "手账本。")
    ask(98, "return", "下回得专门跑一趟新店还东西。我答应哪天还什么？", "下周三还杂志。", "下周一还伞。")
    none(99, "我上次办读书会会员卡花了多少钱？", "没说过办卡的费用。")
    ask(100, "book", "要给本期读书会交一篇读后感，写哪本来着？", "《海底两万里》。", "《小王子》。")
    return data


def check(data):
    bank = []
    for who, rows in data.items():
        assert len(rows) == 100
        print(who, [dict(Counter(x["kind"] for x in chunk)) for chunk in
                    (rows[:60], rows[60:80], rows[80:])])
        queries = [x["user"] for x in rows if x["kind"] in ("ask", "none")]
        assert len(set(queries)) == len(queries)
        assert Counter(x["kind"] for x in rows[80:]) == {"ask": 16, "none": 4}
        for t, item in enumerate(rows, 1):
            assert bool(item["gold"]) == (item["kind"] == "ask")
            for g in item["gold"]:
                assert 1 <= g < t and g <= 80 and rows[g-1]["kind"] == "fact"
            if item["kind"] == "fact":
                bank.append(item["user"])
    assert len(set(bank)) == len(bank)
    for a, b in zip(data["A"][60:], data["B"][60:]):
        if a["kind"] in ("ask", "none"):
            assert a["kind"] == b["kind"] and a["user"] == b["user"]
    print("Unique bank items", len(bank))


if __name__ == "__main__":
    result = build()
    check(result)
    Path(__file__).with_name("corpus.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
