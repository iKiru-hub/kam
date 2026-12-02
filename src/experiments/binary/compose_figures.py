"""Assemble editable binary figures from regenerated data panels and SVG diagrams.

Schematic dimensions are layout coordinates in points, not model parameters.
The data panels are embedded unchanged and retain their vector text and axes.
"""
from pathlib import Path
import argparse
import math
import re
import subprocess
import xml.etree.ElementTree as ET

NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
INK, PURPLE, GREEN = '#222222', '#7754a1', '#27864b'


def element(parent, tag, **attrs):
    return ET.SubElement(parent, f'{{{NS}}}{tag}', {k.replace('_', '-'): str(v) for k, v in attrs.items()})


def canvas(width, height):
    root = ET.Element(f'{{{NS}}}svg', width=f'{width}pt', height=f'{height}pt', viewBox=f'0 0 {width} {height}')
    element(root, 'rect', width=width, height=height, fill='white')
    return root


def text(root, x, y, value, size=9, anchor='middle', weight='normal', color=INK):
    node = element(root, 'text', x=x, y=y, font_family='Arial, DejaVu Sans, sans-serif',
                   font_size=size, text_anchor=anchor, font_weight=weight, fill=color)
    node.text = value


def heading(root, x, y, letter, title):
    text(root, x, y, letter, 12, 'start', 'bold')
    text(root, x+23, y, title, 9, 'start')


def box(root, x, y, width, height, label, color=INK):
    element(root, 'rect', x=x-width/2, y=y-height/2, width=width, height=height,
            rx=3, fill='white', stroke=color, stroke_width=.9)
    text(root, x, y+3, label, color=color)


def arrow(root, x1, y1, x2, y2, color=INK, dashed=False):
    attrs = dict(x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=1)
    if dashed:
        attrs['stroke_dasharray'] = '3 2'
    element(root, 'line', **attrs)
    dx, dy = x2-x1, y2-y1
    length = math.hypot(dx, dy)
    ux, uy = dx/length, dy/length
    points = [(x2,y2), (x2-5*ux+2*uy,y2-5*uy-2*ux), (x2-5*ux-2*uy,y2-5*uy+2*ux)]
    element(root, 'polygon', points=' '.join(f'{x},{y}' for x,y in points), fill=color)


def embed(root, path, x, y, width):
    panel = ET.parse(path).getroot()
    _, _, native_width, _ = map(float, panel.get('viewBox').split())
    prefix = path.stem + '_'
    ids = {n.get('id'): prefix+n.get('id') for n in panel.iter() if n.get('id')}
    # Namespace references so independent Matplotlib panels can share a canvas.
    for node in panel.iter():
        for key, value in list(node.attrib.items()):
            if key == 'id':
                value = ids[value]
            elif value.startswith('#') and value[1:] in ids:
                value = '#' + ids[value[1:]]
            else:
                value = re.sub(r'url\(#([^)]*)\)', lambda m: f'url(#{ids.get(m[1], m[1])})', value)
            node.set(key, value)
    group = element(root, 'g', transform=f'translate({x} {y}) scale({width/native_width})')
    group.extend(panel)


def figure_one(panels):
    root = canvas(580, 646)
    heading(root, 8, 18, 'A', 'An instruction gates a write')
    box(root, 40, 84, 48, 28, 'CA3')
    box(root, 142, 84, 48, 28, 'CA1')
    arrow(root, 64, 84, 118, 84, PURPLE)
    text(root, 92, 103, 'Plastic W', 8)
    text(root, 142, 43, 'IS (CA1 instruction)', 9, color=PURPLE)
    arrow(root, 142, 49, 142, 70, PURPLE, True)
    text(root, 90, 130, 'No instruction → no update', 8)

    heading(root, 200, 18, 'B', 'Instructed synaptic targets')
    text(root, 287, 47, 'For an instructed CA1 cell:', 8)
    text(root, 287, 76, 'Active CA3 input: W → 1', 9)
    text(root, 287, 100, 'Inactive CA3 input: W → 0', 9)
    text(root, 287, 130, 'Instantaneous eligibility approximation', 7.5)

    heading(root, 395, 18, 'C', 'Weight update')
    text(root, 485, 61, 'ΔW = αR · IS · (ET − W)', 10)
    text(root, 485, 89, 'At α = 0.8, R = IS = 1:', 8)
    text(root, 485, 112, '20% old weight + 80% current key', 8)

    heading(root, 8, 165, 'D', 'Retrieval circuit')
    for x,y,label in [(48,205,'EC-in'),(159,205,'CA3'),(159,276,'CA1'),(48,276,'EC-out')]:
        box(root,x,y,58,28,label)
    arrow(root,77,205,130,205)
    text(root,104,192,'Fixed random',7)
    arrow(root,159,219,159,262,PURPLE)
    text(root,180,244,'Plastic W',8,'start',color=PURPLE)
    arrow(root,130,276,77,276,GREEN)
    text(root,104,303,'Fixed pretrained decoder',8,color=GREEN)
    text(root,126,328,'Recall uses no instruction or plasticity',8)
    heading(root, 305, 165, 'E', 'Spatial–sensory input')
    embed(root,panels/'Figure_1_E.svg',305,185,265)

    heading(root, 8, 357, 'F1', 'Field induction')
    heading(root, 238, 357, 'F2', 'Synaptic weights')
    embed(root,panels/'Figure_1_F1.svg',4,365,220)
    embed(root,panels/'Figure_1_F2.svg',230,365,345)
    heading(root, 8, 520, 'G1', 'Random instruction: example')
    heading(root, 305, 520, 'G2', 'Immediate reconstruction')
    embed(root,panels/'Figure_1_G1.svg',4,527,293)
    embed(root,panels/'Figure_1_G2.svg',303,527,275)
    return root


def figure_two(panels):
    root = canvas(590, 407)
    heading(root, 8, 18, 'A', 'How a content-aware instruction enters storage')
    text(root, 8, 49, 'WRITE', 8, 'start', 'bold', PURPLE)
    for x,label in [(100,'EC input'),(250,'Fixed encoder E'),(425,'CA1 instruction (IS)')]:
        box(root,x,46,110 if x!=425 else 130,27,label)
    arrow(root,155,46,195,46,GREEN)
    arrow(root,305,46,360,46,GREEN)
    box(root,250,101,110,27,'CA3 trace (ET)')
    arrow(root,100,60,100,101)
    arrow(root,100,101,195,101)
    box(root,425,101,130,27,'Write ΔW with ET, IS')
    arrow(root,305,101,360,101,PURPLE)
    arrow(root,425,60,425,87,PURPLE,True)
    text(root,8,147,'RECALL',8,'start','bold')
    text(root,100,147,'Same input',9)
    arrow(root,146,144,195,144)
    text(root,250,147,'CA3 → CA1',9)
    arrow(root,305,144,360,144,GREEN)
    text(root,425,147,'Fixed decoder → output',9)
    text(root,295,171,'Encoder and decoder are pretrained together; recall has no instruction.',8)
    for letter,x,width in [('B',4,175),('C',183,210),('D',397,190)]:
        text(root,x+4,195,letter,12,'start','bold')
        embed(root,panels/f'Figure_2_{letter}.svg',x,200,width)
    return root


def compose(panels, output):
    output.mkdir(parents=True, exist_ok=True)
    for number, make in [(1,figure_one),(2,figure_two)]:
        path = output/f'figure_{number}.svg'
        ET.ElementTree(make(panels/f'Figure_{number}')).write(path,encoding='utf-8',xml_declaration=True)
        for suffix in ('pdf','png'):
            subprocess.run(['rsvg-convert','-b','white','-f',suffix,
                            *(['-w','2400'] if suffix=='png' else []),
                            '-o',str(path.with_suffix('.'+suffix)),str(path)],check=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    compose(args.panels,args.out)
