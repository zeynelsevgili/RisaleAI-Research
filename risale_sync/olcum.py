"""Pure metrics. Inputs are independent counts or matched timestamps in media ms."""
from math import ceil
from statistics import median

def positive_or_zero(*counts):
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError('counts must be nonnegative integers')

def ratio(a,b):
    return a/b if b else None

def text_scores(correct, wrong, blank, no_match=0, false_link=0):
    positive_or_zero(correct,wrong,blank,no_match,false_link)
    if false_link>no_match:
        raise ValueError('false_link > no_match')
    answered=correct+wrong
    n=answered+blank
    return dict(correct=correct,wrong=wrong,blank=blank,answerable=n,
                no_match=no_match,false_link=false_link,precision=ratio(correct,answered),
                coverage=ratio(answered,n),correct_over_all=ratio(correct,n),
                false_link_rate=ratio(false_link,no_match))

def timing(reference_ms, predicted_ms, tolerance_ms=250):
    """Each predicted_ms belongs to the same word occurrence or is None.
    An omitted or incorrect word remains in the denominator. Snapshot P95 = nearest rank.
    """
    positive_or_zero(tolerance_ms)
    if len(reference_ms)!=len(predicted_ms):
        raise ValueError('one prediction slot per reference')
    deltas=[]
    for real,pred in zip(reference_ms,predicted_ms):
        positive_or_zero(real)
        if pred is not None:
            positive_or_zero(pred)
            deltas.append(abs(pred-real))
    deltas.sort()
    n=len(reference_ms)
    m=len(deltas)
    hit=sum(x<=tolerance_ms for x in deltas)
    return dict(samples=n,matched=m,unmatched=n-m,word_coverage=ratio(m,n),
                median_abs_ms=median(deltas) if m else None,
                p95_abs_ms=deltas[ceil(.95*m)-1] if m else None,
                tolerance_ms=tolerance_ms,within_count=hit,within_all=ratio(hit,n))

def joint(source_ok,target_ok):
    """Same control moments. Blank/incorrect on one screen is False."""
    if len(source_ok)!=len(target_ok) or any(type(x) is not bool for x in [*source_ok,*target_ok]):
        raise ValueError('need paired booleans')
    n=len(source_ok)
    k=sum(x and y for x,y in zip(source_ok,target_ok))
    return dict(samples=n,both_correct=k,joint_accuracy=ratio(k,n))

def progress(done,total):
    positive_or_zero(done)
    if total is not None:
        positive_or_zero(total)
        if done>total:
            raise ValueError('progress exceeds total')
    return dict(done=done,total=total,fraction=ratio(done,total))
