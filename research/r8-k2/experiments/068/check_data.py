from build import Index, norm
for typ in ('char','token'):
    a=norm('ＡＢＣＤＥＦＧ　ＨＩＪＫＬＭ') if typ=='char' else list(range(13))
    b='abcdefghijklm' if typ=='char' else list(range(13))
    tab=Index(8)
    tab.add(a)
    assert not tab.hit(b[:12])
    assert not tab.hit(b[1:]+b[:1])
    assert tab.hit(b[1:]+b)
    assert tab.hit(b)
print("13-gram boundary and positive controls passed")
