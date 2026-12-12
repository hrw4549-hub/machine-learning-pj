"""Create a compact Chinese PDF from the verified Task 4 report directory."""
import argparse
import csv
import html
import json
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    root=args.report.resolve()
    pdfmetrics.registerFont(TTFont('YaHei','C:/Windows/Fonts/msyh.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('YaHeiBold','C:/Windows/Fonts/msyhbd.ttc',subfontIndex=0))
    navy=colors.HexColor('#123452');blue=colors.HexColor('#1976a3');gray=colors.HexColor('#526476')
    style=ParagraphStyle('body',fontName='YaHei',fontSize=9.5,leading=16,spaceAfter=8,wordWrap='CJK',textColor=navy)
    title=ParagraphStyle('title',parent=style,fontName='YaHeiBold',fontSize=24,leading=34,spaceAfter=14)
    h1=ParagraphStyle('h1',parent=style,fontName='YaHeiBold',fontSize=15,leading=23,spaceBefore=15,spaceAfter=10,keepWithNext=True)
    h2=ParagraphStyle('h2',parent=style,fontName='YaHeiBold',fontSize=11,leading=18,spaceBefore=10,spaceAfter=7,keepWithNext=True)
    small=ParagraphStyle('small',parent=style,fontSize=8,leading=12,spaceAfter=5)
    table_style=ParagraphStyle('table',parent=small,fontSize=8,leading=12,spaceAfter=0)
    doc=SimpleDocTemplate(str(args.output),pagesize=(595.28,841.89),leftMargin=45,rightMargin=45,topMargin=47,bottomMargin=43,
                          title='Lift 闭环评测与消融 - 本机独立复验',author='PJ7 小组 / 任务4')
    width=doc.width
    story=[]
    def para(s,st=style):
        s=html.escape(s).replace('**','').replace('`','')
        s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'\1（\2）',s)
        return Paragraph(s,st)
    def figure(path,maxheight=245):
        iw,ih=ImageReader(str(path)).getSize();scale=min(width/iw,maxheight/ih)
        return Image(str(path),width=iw*scale,height=ih*scale)
    lines=(root/'评测报告.md').read_text(encoding='utf-8').splitlines()
    i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:
            i+=1;continue
        if line.startswith('# '):
            story+=[para('PJ7 / TASK 04',small),para('Lift 闭环评测与消融',title),para('本机独立复验 · 固定模型 · 同初态对照',h2),Spacer(1,10)]
            i+=1;continue
        if line.startswith('## '):
            heading=line[3:]
            if heading in ['失败案例','独立核验与复现边界']:
                story.append(PageBreak())
            story.append(para(heading,h1));i+=1;continue
        if line.startswith('### '):
            block=[para(line[4:],h2)]
            i+=1
            while i<len(lines) and not lines[i].strip().startswith('##'):
                content=lines[i].strip()
                match=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',content)
                if match:
                    block.extend([figure(root/match[2],210),Spacer(1,8)])
                elif content:
                    block.append(para(content,style))
                i+=1
            story.append(KeepTogether(block))
            continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',c) for c in cells):rows.append(cells)
                i+=1
            n=len(rows[0]);w=[width/n]*n
            if n==5:w=[70,60,72,150,width-352]
            if n==6:w=[56,65,65,100,115,width-401]
            data=[[para(c,table_style) for c in row] for row in rows]
            t=Table(data,colWidths=w,repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8f1f6')),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LINEBELOW',(0,0),(-1,0),1,blue),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#d6e0e7')),
                ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
            story.extend([t,Spacer(1,10)]);continue
        match=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',line)
        if match:
            path=root/match[2]
            height=185 if path.name=='execution_ablation.png' else 245
            story.append(figure(path,height));story.append(Spacer(1,8));i+=1;continue
        if line.startswith('- '):line='• '+line[2:]
        story.append(para(line,small if line.startswith('http') or line.startswith('• ') else style));i+=1

    def page(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#d9e3eb'));canvas.line(45,39,550,39)
        canvas.setFont('YaHei',8);canvas.setFillColor(gray)
        canvas.drawString(45,25,'PJ7 | 任务4本机独立复验 | 2026-11-15')
        canvas.drawRightString(550,25,str(doc.page))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    doc.build(story,onFirstPage=page,onLaterPages=page)
    print(args.output)


if __name__=='__main__':main()
