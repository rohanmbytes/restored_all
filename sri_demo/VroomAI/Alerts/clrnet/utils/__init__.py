# clrnet/utils/__init__.py
class FakeUtils:
    def __init__(self):
        print("Fake clrnet.utils loaded!")

def fake_function():
    return "This is a fake function inside clrnet.utils"

# Assign a dummy object if needed
utils = FakeUtils()
