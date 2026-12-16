"""Builds POC_presentation.pptx from the cut clips in POC_video/clips (run from the repo root)."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parent
CLIPS = ROOT / 'clips'
IMG = ROOT.parent / 'docs' / 'assets' / 'telemetry.png'
OUT = ROOT / 'POC_presentation.pptx'

INK, MUTED, ACCENT = RGBColor(0x1F, 0x1A, 0x17), RGBColor(0x6B, 0x62, 0x5C), RGBColor(0x9A, 0x4A, 0x24)
DARK, ON_DARK, DARK_MUTED = RGBColor(0x17, 0x13, 0x10), RGBColor(0xF4, 0xEF, 0xEA), RGBColor(0xB9, 0xAE, 0xA5)
GLOW, CARD, CARD_DARK, LINE = RGBColor(0xE8, 0x95, 0x5C), RGBColor(0xF6, 0xEF, 0xE9), RGBColor(0x2A, 0x23, 0x1E), RGBColor(0x8A, 0x7F, 0x77)
HEAD, BODY, MONO = 'Cambria', 'Calibri', 'Courier New'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(dark=False, notes=''):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = DARK if dark else RGBColor(0xFF, 0xFF, 0xFF)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, bullets=False):
    """runs: a string, or a list of paragraphs; a paragraph is a string or a list of (text, overrides)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate([runs] if isinstance(runs, str) else runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(space)
        if bullets:
            pPr = p._p.get_or_add_pPr()
            pPr.set('marL', str(Inches(0.25))), pPr.set('indent', str(-Inches(0.25)))
            etree.SubElement(pPr, qn('a:buChar'), char='•')
        for chunk, extra in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = chunk
            f = r.font
            f.size, f.name, f.bold = Pt(extra.get('size', size)), extra.get('font', font), extra.get('bold', bold)
            f.color.rgb = extra.get('color', color)
    return tb


def box(s, x, y, w, h, title, sub='', fill=CARD, border=LINE, tcolor=INK, scolor=MUTED, tsize=15, ssize=12):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.08
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb, shp.line.width = border, Pt(1)
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    for m in ('margin_left', 'margin_right'):
        setattr(tf, m, Inches(0.12))
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(tsize), True, BODY, tcolor
    if sub:
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = sub
        r2.font.size, r2.font.name, r2.font.color.rgb = Pt(ssize), BODY, scolor
    return shp


def arrow(s, x1, y1, x2, y2, color=LINE, label='', lcolor=MUTED, lx=None, ly=None, lw=2.6):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = color, Pt(1.75)
    etree.SubElement(c.line._get_or_add_ln(), qn('a:tailEnd'), type='triangle', w='med', len='med')
    if label:
        text(s, lx if lx is not None else (x1 + x2) / 2 - lw / 2, ly if ly is not None else (y1 + y2) / 2 - 0.42,
             lw, 0.4, label, size=11, color=lcolor, align=PP_ALIGN.CENTER)


def title(s, t, dark=False, kicker=''):
    if kicker:
        text(s, 0.6, 0.38, 12, 0.3, kicker.upper(), size=11, bold=True, color=GLOW if dark else ACCENT)
    text(s, 0.6, 0.62, 12.1, 0.75, t, size=32, bold=True, font=HEAD, color=ON_DARK if dark else INK)


def video(s, name, x, y, w, h, poster=None):
    p = CLIPS / name
    s.shapes.add_movie(str(p), Inches(x), Inches(y), Inches(w), Inches(h),
                       poster_frame_image=str(poster or p.with_suffix('.jpg')), mime_type='video/mp4')


# 1. Introduction ------------------------------------------------------------------------------
s = slide(notes=(
    'The project detects aim cheats in Counter-Strike 2 from recorded match telemetry, not from screenshots '
    'or memory scanning. For every fight we take the 4 seconds before the first bullet hit: aim angles, '
    'movement, firing and recoil, 39 signals sampled 64 times per second. A model scores each fight and then '
    'the whole player-match. The output is a calibrated score and review flags for a human; nothing is '
    'banned automatically. On the held-out CS2CD test set it reaches 0.973 ROC-AUC; part of that comes from '
    'weapon choice, and with the weapon mix balanced it is 0.904.'))
text(s, 0.6, 0.55, 4.4, 0.3, 'CS2 ANTI-CHEAT · MACHINE LEARNING', size=11, bold=True, color=ACCENT)
text(s, 0.6, 0.9, 4.4, 1.9, 'Spotting aim cheats in CS2 from match telemetry', size=32, bold=True, font=HEAD)
text(s, 0.6, 2.95, 4.3, 2.4, [
    'Input: the 4 seconds of aim, movement and firing before each first hit (256 ticks × 39 signals)',
    'A CNN + tree model scores every fight, then the whole player-match',
    'Output: a calibrated score and review flags for a human, never an automatic ban',
], size=15, bullets=True, space=10)
text(s, 0.6, 5.45, 4.3, 0.85, [[('0.973', {'size': 44, 'bold': True, 'font': HEAD, 'color': ACCENT})]])
text(s, 0.6, 6.3, 4.3, 0.75, 'ROC-AUC on 1,130 held-out CS2CD player-matches; 0.904 when the weapon mix is '
     'balanced', size=12, color=MUTED)
s.shapes.add_picture(str(IMG), Inches(5.3), Inches(0.75), height=Inches(6.0))

# 2. ML architecture ---------------------------------------------------------------------------
s = slide(notes=(
    'Each encounter window is 256 ticks by 39 channels. A temporal CNN reads it: a 7-wide convolution, then '
    'four residual blocks with dilations 1, 2, 4 and 4 so later layers see longer stretches of time, then mean '
    'and max pooling into a 64-number summary. A small head turns that into the encounter score, which is the '
    'number printed per fight in the terminal. The player-match score averages all of a player\'s encounters. '
    'A LightGBM tree model on pooled encounter summaries is blended in at 25 percent. Platt calibration, fitted '
    'on a separate calibration split, turns the blend into a probability-like score, and fixed thresholds turn '
    'that into review flags. Matches never cross training, validation, calibration and test splits.'))
title(s, 'How the model scores a player', kicker='02 · Model architecture')
Y1, Y2, BH = 1.85, 3.85, 1.35
box(s, 0.6, Y1, 2.75, BH, 'Encounter window', '256 ticks (4 s) × 39 signals\nbefore the first hit')
box(s, 3.85, Y1, 2.75, BH, 'Temporal CNN', 'conv 7 → 4 dilated residual\nblocks → mean + max pool')
box(s, 7.1, Y1, 2.6, BH, 'Encounter score', 'one score per fight\n(printed in the terminal)', fill=RGBColor(0xF3, 0xE3, 0xD6), border=ACCENT)
box(s, 10.2, Y1, 2.55, BH, 'Player-match', 'average over all the\nplayer\'s encounters')
box(s, 3.85, Y2, 2.75, BH, 'LightGBM trees', 'on pooled encounter\nsummaries (25 %)')
box(s, 7.1, Y2, 2.6, BH, 'Blend 75 / 25', 'CNN + trees')
box(s, 10.2, Y2, 2.55, BH, 'Platt calibration', 'fitted on a separate\ncalibration split')
arrow(s, 3.35, Y1 + BH / 2, 3.85, Y1 + BH / 2)
arrow(s, 6.6, Y1 + BH / 2, 7.1, Y1 + BH / 2)
arrow(s, 9.7, Y1 + BH / 2, 10.2, Y1 + BH / 2)
arrow(s, 1.975, Y1 + BH, 1.975, Y2 + BH / 2); arrow(s, 1.975, Y2 + BH / 2, 3.85, Y2 + BH / 2)
arrow(s, 6.6, Y2 + BH / 2, 7.1, Y2 + BH / 2)
arrow(s, 11.475, Y1 + BH, 11.475, Y1 + BH + 0.32); arrow(s, 11.475, Y1 + BH + 0.32, 9.0, Y2)
arrow(s, 9.7, Y2 + BH / 2, 10.2, Y2 + BH / 2)
text(s, 5.9, 5.65, 2.6, 0.35, 'REVIEW THRESHOLDS', size=11, bold=True, color=ACCENT)
for i, (name, val) in enumerate([('f1', '0.211'), ('accuracy', '0.257'), ('strict · 1 % FPR', '0.853')]):
    box(s, 5.9 + i * 2.35, 6.0, 2.15, 0.75, val, name, tsize=18, ssize=11)
arrow(s, 11.675, Y2 + BH, 11.675, 6.0)
text(s, 0.6, 5.65, 5.0, 1.5, [
    [('Test set: ', {'bold': True}), ('ROC-AUC 0.973; 0.904 with the weapon mix balanced', {})],
    [('Strict threshold: ', {'bold': True}), ('67 true positives, 4 false alarms of 916 negative-label', {})],
    [('Splits by whole match: ', {'bold': True}), ('477 train · 119 val · 79 calib · 120 test', {})],
], size=13, space=4)

# 3. Server architecture -----------------------------------------------------------------------
s = slide(notes=(
    'For the live test I host a CS2 dedicated server on my laptop. My friend plays from home and connects '
    'through Tailscale, a private VPN, so the server is never exposed to the internet. Metamod loads '
    'CounterStrikeSharp, which loads my AnticheatTelemetry plugin. The plugin records only players who gave '
    'consent: their view angles, position and weapon state 64 times per second, plus hit and shot events, '
    'into a capture file. live_scoring.py follows that file; when a hit can be resolved it builds the same '
    '4-second window used in training and runs the frozen model from the previous slide. The result is '
    'printed in the terminal about half a second after the hit. rcon.py sends admin commands: bots, money, '
    'restarts. Nothing kicks or bans anyone.'))
title(s, 'Live pipeline: from the game server to a prediction', kicker='03 · Server architecture')
box(s, 0.6, 2.2, 2.0, 1.5, "Friend's PC", 'CS2 client, at home')
cont = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(3.55), Inches(1.6), Inches(9.2), Inches(4.75))
cont.adjustments[0] = 0.04
cont.fill.solid(); cont.fill.fore_color.rgb = RGBColor(0xFB, 0xF8, 0xF5)
cont.line.color.rgb, cont.line.width = ACCENT, Pt(1.25)
cont.shadow.inherit = False
text(s, 3.8, 1.72, 6, 0.3, 'MY LAPTOP (SERVER HOST)', size=11, bold=True, color=ACCENT)
R1, R2, BH = 2.2, 4.4, 1.5
box(s, 3.85, R1, 2.6, BH, 'CS2 dedicated server', 'de_dust2 · 10 bots\n64 ticks per second')
box(s, 6.85, R1, 2.75, BH, 'Telemetry plugin', 'Metamod → CounterStrikeSharp\n→ AnticheatTelemetry')
box(s, 10.0, R1, 2.5, BH, 'Capture file', '.ndjson: aim, position,\nhits and shots')
box(s, 3.85, R2, 2.6, BH, 'rcon.py', 'admin commands:\nbots, money, restart')
box(s, 6.85, R2, 2.75, BH, 'Terminal + log', 'one prediction line\nper fight', fill=RGBColor(0xF3, 0xE3, 0xD6), border=ACCENT)
box(s, 10.0, R2, 2.5, BH, 'live_scoring.py', 'builds the 4 s window,\nruns the frozen model')
arrow(s, 2.6, R1 + 0.75, 3.85, R1 + 0.75, label='Tailscale VPN', lx=2.65, ly=R1 + 0.05, lw=0.85)
arrow(s, 6.45, R1 + 0.75, 6.85, R1 + 0.75)
arrow(s, 9.6, R1 + 0.75, 10.0, R1 + 0.75)
arrow(s, 11.25, R1 + BH, 11.25, R2)
arrow(s, 10.0, R2 + 0.75, 9.6, R2 + 0.75)
arrow(s, 5.15, R2, 5.15, R1 + BH)
text(s, 0.6, 6.6, 12.1, 0.5, [[('Hit → prediction in 0.4–1.1 s', {'bold': True}),
                                ('   ·   only consenting SteamIDs are recorded   ·   review signal only, no automatic kick or ban', {})]],
     size=13, color=MUTED)

# 4-5. Proof-of-concept videos -----------------------------------------------------------------
for name, poster, head, kick, side, notes in [
    ('poc_gameplay_720p.mp4', 'poster_gameplay.jpg', 'Proof of concept: the gameplay', '04 · Live test, part 1', [
        'My friend plays from home over Tailscale',
        'Dust2 against 10 hard bots',
        'An AWP round, then an M4A4 round',
        'Clip length 1:47'],
     'This is my friend playing live on my server from his house. First an AWP round around Mid Doors, then an '
     'M4A4 round. Every fight he wins is scored live; the next slide shows the terminal at the same time.'),
    ('poc_terminal.mp4', 'poster_terminal.jpg', 'Proof of concept: the live predictions', '05 · Live test, part 2', [
        'The scorer running on the server laptop',
        'One line per fight, about 0.5 s after the hit',
        'Starts 7 s before the gameplay clip',
        'Each line: weapon, encounter score, player-match score, flags, latency'],
     'This is the terminal recorded at the same time. Each line is one fight: who hit whom with which weapon, '
     'the encounter score for that fight, the player-match score so far and the review flags. The last number '
     'is the delay between the hit and the prediction. The Discord banner is from the screen share.'),
]:
    s = slide(dark=True, notes=notes)
    title(s, head, dark=True, kicker=kick)
    video(s, name, 0.6, 1.55, 9.24, 5.2, poster=CLIPS / poster)
    text(s, 10.2, 1.6, 2.6, 5.0, side, size=15, color=ON_DARK, bullets=True, space=12)

# 6-9. Examples --------------------------------------------------------------------------------
def score_block(s, x, y, w, score, label, note):
    text(s, x, y, w, 1.0, [[(score, {'size': 54, 'bold': True, 'font': HEAD, 'color': GLOW})]])
    text(s, x, y + 0.95, w, 0.6, [[(label + '  ', {'color': DARK_MUTED}), (note, {'bold': True})]], size=13, color=ON_DARK)


def terminal_box(s, x, y, w, lines):
    term = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.55))
    term.adjustments[0] = 0.15
    term.fill.solid(); term.fill.fore_color.rgb = RGBColor(0x0B, 0x0A, 0x09)
    term.line.color.rgb, term.line.width = RGBColor(0x4A, 0x40, 0x39), Pt(1)
    term.shadow.inherit = False
    text(s, x + 0.15, y + 0.1, w - 0.3, 0.4, lines, size=10, font=MONO, color=ON_DARK, space=2)


# 6. Focus: the kill through the door and its 4-second window ----------------------------------
s = slide(dark=True, notes=(
    'This is the kill through Mid Doors at 0:06. Remember the model never sees the moment of the kill on its '
    'own: it takes the encounter from 4 seconds back, 256 ticks before the hit. This window starts with the '
    'previous shot, where he was scoped on this exact bot and could see it in the gap. Then he unscopes and '
    'turns away, up to 44 degrees, comes back onto the bot\'s position within about one degree at minus 1.25 '
    'seconds, scopes in and fires through the door. To the model this is ordinary tracking of a target he had '
    'already seen, so it scores 0.032 and there is no wallhack-like signal. The model has no wall or visibility '
    'input at all; it only sees aim, movement and firing.'))
title(s, 'The kill through the door: what the 4 s window saw', dark=True, kicker='06 · Focus: AWP kill at Mid Doors')
video(s, '1_awp_through_mid_doors.mp4', 0.6, 1.5, 5.6, 4.2)
X, W = 6.6, 6.15
score_block(s, X, 1.45, W, '0.032', 'encounter score', 'the kill through the closed door (clip 0:06)')
text(s, X, 3.05, W, 2.0, [
    'The model scores the 4 s before the hit, and this window starts with shot 1, when he already saw the bot',
    'He turns away, comes back and traces the body through the door',
    'To the model: normal tracking of a target he had seen, so no wallhack flag',
], size=15, color=ON_DARK, bullets=True, space=8)
terminal_box(s, X, 5.15, W, '[21:28:28] bot:28 (awp) | encounter score 0.032')
# timeline of the 4-second window (seconds before the kill), from the capture
TX, TW, TY = 0.6, 12.15, 6.25
def tx(sec):  # -4..0 s -> inches
    return TX + (sec + 4) / 4 * TW
for a, b, col, lab in [(-4, -3, GLOW, 'scoped on the bot · shot 1 at −3.0 s'),
                       (-2.75, -1.5, RGBColor(0x6B, 0x5E, 0x55), 'turns away (up to 44°)'),
                       (-1.25, -0.75, RGBColor(0xC9, 0xB8, 0xAA), 'back on the bot (1°)'),
                       (-0.75, 0, GLOW, 'scopes · kill through door')]:
    seg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(tx(a)), Inches(TY), Inches(tx(b) - tx(a)), Inches(0.2))
    seg.fill.solid(); seg.fill.fore_color.rgb = col; seg.line.fill.background(); seg.shadow.inherit = False
    text(s, tx(a), TY + 0.27, tx(b) - tx(a), 0.3, lab, size=11, color=ON_DARK)
for sec in (-4, -3, -2, -1, 0):
    text(s, tx(sec) if sec == -4 else (tx(sec) - 0.6 if sec == 0 else tx(sec) - 0.3), TY - 0.3, 0.6, 0.25, f'{sec} s', size=10,
         color=DARK_MUTED, align=PP_ALIGN.RIGHT if sec == 0 else (PP_ALIGN.LEFT if sec == -4 else PP_ALIGN.CENTER))

# 7. The biggest score was a misread (a fail) ---------------------------------------------------
s = slide(dark=True, notes=(
    'Now the fail. The highest score of the whole session, 0.903, is shot 1 at 0:03, which did not kill. For '
    'the full 4 seconds before it, his aim stayed within about one degree of the bot: he was holding the angle '
    'on the gap in Mid Doors. Only the bot\'s leg was visible through the gap, and 83 damage fits an AWP leg '
    'hit (the capture does not record the hit location, so this is inferred from the damage and the video). '
    'Because the model has no visibility information, steady aim on an almost hidden target looks exactly like '
    'a wallhack, so it gave a high score to a legitimate shot. That is a false positive at the encounter level, '
    'and it shows why these scores go to a human reviewer instead of banning automatically.'))
title(s, 'The highest score was a misread', dark=True, kicker='07 · A fail we can learn from')
s.shapes.add_picture(str(CLIPS / 'gap_leg.jpg'), Inches(0.6), Inches(1.5), height=Inches(4.5))
text(s, 0.6, 6.1, 6.2, 0.6, 'Scope view just before shot 1 (clip 0:03): only part of the bot shows in the gap',
     size=12, color=DARK_MUTED)
X, W = 7.3, 5.45
score_block(s, X, 1.45, W, '0.903', 'encounter score', 'shot 1, highest of all 32 fights')
text(s, X, 3.05, W, 2.1, [
    'His aim stayed within about 1° of the bot for the whole 4 s, holding the gap',
    'Only the leg showed; 83 damage fits an AWP leg hit',
    'No visibility input, so steady aim on a nearly hidden target looked like a wallhack: a false high score',
], size=15, color=ON_DARK, bullets=True, space=8)
terminal_box(s, X, 5.35, W, '[21:28:25] bot:28 (awp) | encounter score 0.903')

EXAMPLES = [
    ('3_clean_m4_tap.mp4', '08 · Example: a clean shot', 'Clean peek and tap: almost zero', '0.001',
     'Lowest encounter score of the session',
     ['Peeks the Catwalk corner with the M4A4',
      'The bot is in plain sight; one tap, kill',
      'Normal, smooth aim before the hit'],
     '[21:29:35] bot:32 (m4a1) | encounter score 0.001 | player-match 0.277',
     'Gameplay clip 1:13',
     'A normal fight: he peeks the corner, the bot is visible, one tap and the bot dies. The aim before the hit '
     'is smooth and ordinary, and the model gives 0.001, the lowest score of the session.'),
    ('4_fast_switch_m4.mp4', '09 · Example: a flick', 'Fast flick between two bots: still low', '0.039',
     'A fast flick is not automatically suspicious',
     ['Spraying in the CT tunnel, he flicks from one bot to the next',
      'View turns at over 100° per second just before the hit',
      'The model looks at the whole 4 s pattern, not only speed'],
     '[21:29:55] bot:24 (m4a1) | encounter score 0.039 | player-match 0.258',
     'Gameplay clip 1:33',
     'Here he flicks from one bot to another while spraying; the view turns at more than 100 degrees per second '
     'just before the hit. The score is still only 0.039. Fast human flicks are normal, and the model judges the '
     'whole 4-second pattern, not speed alone. (One earlier M4A4 flick, not in this clip, did score 0.609.)'),
    ('5_deagle_one_tap.mp4', '10 · Example: a different weapon', 'Deagle one-tap: low', '0.152',
     'Same spot as the AWP shots, but the target is visible',
     ['Switches from the AWP to the Desert Eagle at Mid Doors',
      'The bot steps out; one shot, 172 damage, kill',
      'Visible target, normal aim: low score'],
     '[21:28:39] bot:30 (deagle) | encounter score 0.152 | player-match 0.277',
     'Gameplay clip 0:17',
     'Same place, different weapon. He switches to the Desert Eagle and one-taps a bot that walks out of the '
     'door. The target is visible and the aim is ordinary, so the score is low, 0.152.'),
]
for clip, kick, head, score, score_note, bullets, line, when, notes in EXAMPLES:
    s = slide(dark=True, notes=notes)
    title(s, head, dark=True, kicker=kick)
    video(s, clip, 0.6, 1.55, 6.93, 5.2)
    X, W = 7.95, 4.8
    text(s, X, 1.6, W, 1.0, [[(score, {'size': 54, 'bold': True, 'font': HEAD, 'color': GLOW})]])
    text(s, X, 2.55, W, 0.6, [[('encounter score  ', {'color': DARK_MUTED}), (score_note, {'bold': True})]],
         size=13, color=ON_DARK)
    text(s, X, 3.25, W, 2.0, bullets, size=15, color=ON_DARK, bullets=True, space=8)
    term = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(X), Inches(5.4), Inches(W), Inches(0.85))
    term.adjustments[0] = 0.1
    term.fill.solid(); term.fill.fore_color.rgb = RGBColor(0x0B, 0x0A, 0x09)
    term.line.color.rgb, term.line.width = RGBColor(0x4A, 0x40, 0x39), Pt(1)
    term.shadow.inherit = False
    text(s, X + 0.15, 5.5, W - 0.3, 0.7, line, size=10, font=MONO, color=ON_DARK, space=2)
    text(s, X, 6.4, W, 0.35, when, size=12, color=DARK_MUTED)

# 10. What the session shows --------------------------------------------------------------------
s = slide(notes=(
    'Putting the fights from the clip side by side. The highest score, 0.903, was a misread: steady aim on a bot '
    'whose leg showed through the gap. The wallbang kill scored 0.032 because its 4-second window shows he had '
    'already seen the bot. Shots at visible targets in the clip, with the AWP, the M4A4 or the Deagle, all stay '
    'at or below 0.221. The lenient thresholds flag about 7% of clean players. My friend landed right on that '
    'line, 0.258 against 0.257, because of the AWP play. The strict threshold, which real enforcement would '
    'use, 0.853, wasn\'t reached. This is one legitimate player against bots, so it shows the live pipeline '
    'works; it does not measure how many real cheaters would be caught.'))
title(s, 'What the live session shows', kicker='11 · Results and limits')
rows = [('Clip', 'Shot', 'Weapon', 'Score'),
        ('0:03', 'Mid Doors gap, bot barely visible', 'AWP', '0.903'),
        ('0:15', 'Mid Doors gap again, no kill', 'AWP', '0.736'),
        ('0:26', 'Bot visible, hit but no kill', 'Deagle', '0.221'),
        ('0:17', 'One-tap, bot visible', 'Deagle', '0.152'),
        ('0:23', 'Holding an angle, bot walks in', 'AWP', '0.060'),
        ('1:33', 'Fast flick between two bots', 'M4A4', '0.039'),
        ('0:06', 'Kill through the closed door', 'AWP', '0.032'),
        ('1:13', 'Clean peek and tap', 'M4A4', '0.001')]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.65), Inches(7.3), Inches(4.95)).table
for j, w in enumerate((0.8, 4.2, 1.1, 1.2)):
    tbl.columns[j].width = Inches(w)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = ACCENT if i == 0 else (RGBColor(0xF3, 0xE3, 0xD6) if i <= 2 else
                                                       (CARD if i % 2 else RGBColor(0xFF, 0xFF, 0xFF)))
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if j == 3 else PP_ALIGN.LEFT
        r = p.add_run(); r.text = val
        r.font.size, r.font.name = Pt(14), BODY
        r.font.bold = i == 0 or (j == 3 and i <= 2)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if i == 0 else INK
text(s, 8.4, 1.65, 4.35, 5.3, [
    [('A fail: ', {'bold': True}), ('the top score (0.903) was steady aim on a bot whose leg showed in the gap', {})],
    [('Wallbang kill: 0.032, ', {'bold': True}), ('because the 4 s window shows he had already seen the bot', {})],
    [('Visible targets in the clip: ', {'bold': True}), ('all at or below 0.221, with every weapon', {})],
    [('Thresholds: ', {'bold': True}), ('the lenient thresholds flag about 7% of clean players. My friend landed '
                                        'right on that line (0.258 vs 0.257) because of the AWP play. The strict '
                                        'threshold (0.853), which real enforcement would use, wasn\'t reached', {})],
    [('Limits: ', {'bold': True}), ('one legitimate player against bots, no cheater recorded', {})],
], size=13, bullets=True, space=8)

prs.save(OUT)
print('saved', OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')
