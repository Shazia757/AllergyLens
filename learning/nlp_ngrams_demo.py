def generate_ngrams(tokens,n):
    count=0
    ngrams_list=[]
    if not isinstance(tokens,list):
        raise TypeError("Tokens must be a list")
    for token in tokens:
        if not isinstance(token,str):
            raise TypeError("Each token must be a string")
    if not isinstance(n,int) or isinstance(n,bool):
        raise TypeError("n must be integer")
    if n<=0:
        raise ValueError("n must be positive integer")
    if n>len(tokens):
        return []
    for i in range(len(tokens)-n+1):
       ngram=" ".join(tokens[i:i+n]) 
       ngrams_list.append(ngram)
    return ngrams_list
        