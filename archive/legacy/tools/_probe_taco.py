import tacoreader


def main():
    ds = tacoreader.load('tacofoundation:sen2naipv2-crosssensor')
    print('len', len(ds))
    item = ds.read(0)
    for i in range(8):
        try:
            v = item.read(i)
            print(i, type(v), str(v)[:220])
        except Exception as e:
            print(i, 'ERR', type(e).__name__, e)


if __name__ == '__main__':
    main()
