def roc(targets, scores):
    lst = []
    n_pos = 0
    n_neg = 0
    for i in range(len(targets)):
        lst.append([targets[i], scores[i]])
        if targets[i] == 0:
            n_neg += 1
        else:
            n_pos += 1
    sortedlst = sorted(lst, key=lambda x:-x[1])
    recalls = []
    for i in range(len(sortedlst)):
        l = sortedlst[i][0]
        if l == 0:
            if i > 0:
                recalls.append([recalls[i-1][0] + 1 / n_neg, recalls[i-1][1]])
            else:
                recalls.append([1 / n_neg, 0])
        else:
            if i > 0:
                recalls.append([recalls[i-1][0], recalls[i-1][1] + 1 / n_pos])
            else:
                recalls.append([0, 1 / n_pos])
    roc = 0
    for i in range(len(sortedlst)-1):
        dx = recalls[i+1][0] - recalls[i][0]
        meany = (recalls[i+1][1] + recalls[i][1]) / 2
        roc += (dx * meany)
    return roc
