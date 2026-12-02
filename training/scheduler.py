import math

def rate(step,total):
    warm=max(1, round(total*.02))
    if step<=warm:
        return .0003*step/warm
    return .00003+.00027*(1+math.cos(math.pi*(step-warm)/(total-warm)))/2
