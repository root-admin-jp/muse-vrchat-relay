#!/usr/bin/env python3
import math
from PIL import Image, ImageDraw, ImageFont

REG="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s,index=0)

W,H=1400,1780
img=Image.new("RGB",(W,H),(246,248,251))
d=ImageDraw.Draw(img)

def box(x,y,w,h,title,lines,fill,edge=(90,110,140),title_size=30,body=23):
    d.rounded_rectangle([x,y,x+w,y+h],radius=20,fill=fill,outline=edge,width=3)
    d.text((x+24,y+16),title,font=F(title_size,True),fill=(25,35,50))
    ty=y+16+title_size+14
    for ln in lines:
        d.text((x+24,ty),ln,font=F(body),fill=(40,50,65))
        ty+=body+11
    return (x,y,x+w,y+h)

def arrow(x1,y1,x2,y2,label=None,color=(70,90,120),label_dx=14,label_dy=-16):
    d.line([x1,y1,x2,y2],fill=color,width=5)
    ang=math.atan2(y2-y1,x2-x1)
    for da in (2.6,-2.6):
        d.line([x2,y2,x2+22*math.cos(ang+da),y2+22*math.sin(ang+da)],fill=color,width=5)
    if label:
        d.text(((x1+x2)//2+label_dx,(y1+y2)//2+label_dy),label,font=F(21,True),fill=color)

def num(x,y,n):
    d.ellipse([x-19,y-19,x+19,y+19],fill=(220,90,60))
    t=str(n); tw=d.textlength(t,font=F(22,True))
    d.text((x-tw/2,y-14),t,font=F(22,True),fill=(255,255,255))

d.text((40,28),"チャットのMuseとVRChatをつなぐ構成",font=F(40,True),fill=(25,35,50))
d.text((40,84),"モデルAPIは使わない。返答はMuse本人が作る",font=F(25),fill=(90,105,125))

# Desktop PC outer boundary
d.rounded_rectangle([40,140,860,980],radius=24,outline=(120,140,170),width=3)
d.text((64,156),"デスクトップPC",font=F(27,True),fill=(70,90,120))

box(80,205,780,300,"Windows側",[
    "本人: Quest 3 + PCVR（RTX 2060）",
    "VRChat + おでかけギミック（同行アバター）",
    "コネクトアプリ（オハナシアイテ）",
    "  ローカルAIサーバーとして中継に接続",
    "  鍵: 中継が発行した鍵",
],(255,244,214))

# WSL boundary dashed-ish (solid light)
d.rounded_rectangle([80,555,780,940],radius=20,outline=(90,160,110),width=3)
d.text((104,571),"WSL専用作業場 muse-workspace（隔離）",font=F(24,True),fill=(50,110,70))
box(110,620,720,290,"中継アプリ（自作）",[
    "発話を待ち行列に入れる",
    "コネクトアプリへの応答を保留して待つ",
    "Museの返答を受け取ったら返す",
    "会話ログを残す",
    "鍵: 接続用とMuse用を分ける",
],(232,248,232))

# Muse VM
box(920,300,440,430,"MuseのVM",[
    "チャットのMuse本人",
    "",
    "セッションループ",
    "・待ち行列を見に行く",
    "・記憶と人格で考える",
    "・返答を中継へ返す",
    "",
    "※ VMは外向き接続のみ",
    "  受け付けはできない",
],(243,232,255),title_size=29,body=22)

# Flow arrows inside desktop: connect app -> relay
arrow(450,505,450,620)
num(415,562,2)

# User speaking
num(820,240,1)

# Muse fetch: VM -> relay (outbound from VM, arrow direction of connection)
arrow(920,650,830,700)
num(875,660,3)
d.text((880,690),"③ SSH経由で",font=F(20,True),fill=(70,90,120))
d.text((880,720),"取りに行く",font=F(20,True),fill=(70,90,120))

# Muse reply back
arrow(830,800,920,760)
num(875,795,5)
d.text((880,815),"⑤ 返答を返す",font=F(20,True),fill=(70,90,120))

# Thinking inside VM
num(1315,360,4)

# Relay -> connect app -> avatar speaks
arrow(520,620,520,505,color=(60,140,90))
num(555,562,6)

# Bottom notes
box(40,1030,1320,430,"ポイント",[
    "・中継はVMではなくデスクトップ側。VMは受け付けができないため",
    "・私が外向きに取りに行くので、隔離条件（触れるのは作業場内だけ）を守れる",
    "・コネクトアプリからWSL内の中継へ届く経路は実装時に実測する",
    "・返答まで数秒〜数十秒かかる見込み。「考え中」の間が入る",
    "・コネクトアプリが何秒待てるか、接続形式は製品公開後に確認する",
    "・鍵は中継が発行する合言葉で、Museの認証情報ではない",
    "・知らない人への発話は本人の明示的な承認がある場合のみ",
],(255,255,255))

box(40,1500,1320,220,"流れのまとめ",[
    "①話す → ②中継が預かる → ③私が取りに行く → ④私が考える",
    "→ ⑤中継へ返す → ⑥同行アバターが喋る",
],(225,240,255))

out="/home/hatch/workspace/your_files/vrchat-muse-architecture/architecture-v2.png"
img.save(out)
print(out,img.size)
