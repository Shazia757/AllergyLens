def remove_stop_words(token,stop_words):
    result=[]
    if not isinstance(token,list):
        raise TypeError("Token must be list")
    if not isinstance(stop_words,list):
        raise TypeError("Stop words must be list")
    for ind_token in token:
        if not isinstance(ind_token,str):
            raise TypeError("Each token must be string")
    for word in stop_words:
        if not isinstance(word,str):
            raise TypeError("Each word must be string")
    stop_set = {word.lower() for word in stop_words}
    protected_words = {"not", "no", "without", "free", "contains"}
    for ind_token in token:
        normalized_token = ind_token.lower()
        if normalized_token in protected_words or normalized_token not in stop_set:
            result.append(ind_token)
    return result
            
    