import re
import unicodedata

WORDS = re.compile(r'[^\W_]+')


def canonical_words(text):
    return ' '.join(WORDS.findall(unicodedata.normalize('NFC', text).casefold())).encode('utf-8')


def shingles(text):
    words = canonical_words(text).split()
    return set(zip(words, words[1:], words[2:], words[3:], words[4:]))


def jaccard(left, right):
    union = len(left) + len(right)
    if not union:
        return 0.0
    intersection = len(left & right)
    return intersection / (union - intersection)
