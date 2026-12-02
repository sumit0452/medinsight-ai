"""Generate a compact educational result report in memory; no patient identifiers."""
from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from config import MODULES

def create_pdf(result):
    buf=BytesIO(); styles=getSampleStyleSheet(); ink=colors.HexColor('#163346'); teal=colors.HexColor('#087e83')
    styles.add(ParagraphStyle(name='SmallNote',parent=styles['BodyText'],fontSize=9,leading=11,textColor=ink))
    def p(x,style='BodyText'): return Paragraph(escape(str(x)),styles[style])
    def table(rows,widths):
        t=Table([[p(x,'SmallNote') for x in row] for row in rows],colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dceeed')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f0f5f6')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),3),('TOPPADDING',(0,0),(-1,-1),3)]));return t
    cfg=MODULES[result['module']]; m=result['metrics']; story=[p('MedInsight AI','Title'),p('EDUCATIONAL MODEL ANALYSIS','Heading3'),p('Not a medical diagnosis. Not clinically validated. Do not use this output for healthcare decisions.','SmallNote'),Spacer(1,10),p(result['name'],'Heading1'),p('Algorithm: '+result['algorithm_name']),p('Predicted dataset class: '+('positive label' if result['class'] else 'negative label')),p(f"Positive-class model score: {result['score']:.3f} (not a calibrated personal risk estimate)."),p('Positive label: '+cfg['positive']+' | Negative label: '+cfg['negative']),Spacer(1,8),p('Input measurements','Heading2')]
    story.append(table([['Input feature','Entered value']]+[[f['label'],result['values'][f['key']]] for f in cfg['features']],[310,170]))
    story.extend([p('Model evaluation on held-out records','Heading2'),table([['Accuracy','Precision','Recall','F1','ROC-AUC'],[f"{m[k]:.3f}" for k in ['accuracy','precision','recall','f1','auc']]],[96]*5),p('Local explanation (fixed-reference Shapley values)','Heading2'),p(f"Reference score: {result['reference_score']:.3f}. Contributions describe changes in the model score, not medical causes.",'SmallNote'),table([['Feature','Score contribution']]+[[e['feature'],f"{e['value']:+.3f}"] for e in result['explanation']],[340,140])])
    if result['outside_training_range']: story.append(p('Outside observed training range: '+', '.join(result['outside_training_range']),'SmallNote'))
    story.extend([Spacer(1,5),p('Dataset: '+result['source'],'SmallNote'),p('Small, historical datasets can contain sampling bias. No external clinical validation.','SmallNote')])
    def footer(c,d):
        c.setStrokeColor(teal); c.line(55,40,540,40); c.setFont('Helvetica',8);c.setFillColor(ink);c.drawString(55,27,'MedInsight AI | College ML demonstration only');c.drawRightString(540,27,str(d.page))
    SimpleDocTemplate(buf,pagesize=A4,rightMargin=54,leftMargin=54,topMargin=36,bottomMargin=52).build(story,onFirstPage=footer,onLaterPages=footer);return buf.getvalue()
