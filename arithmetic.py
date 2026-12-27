"""Tam sayı, dört işlem ve parantezleri kesin kesir aritmetiğiyle hesapla."""

from fractions import Fraction
import operator
import re

OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
TRANSLATION = str.maketrans({"−": "-", "×": "*", "x": "*", "X": "*", "÷": "/"})


def evaluate(text: str) -> Fraction:
    if len(text) > 128:
        raise ValueError("Expression exceeds 128 characters.")
    tokens = iter(re.findall(r"[0-9]+|\S", text.translate(TRANSLATION)))
    current = next(tokens, None)

    def consume():
        nonlocal current
        previous = current
        current = next(tokens, None)
        return previous

    def value():
        if current in ("+", "-"):
            sign = consume()
            operand = value()
            return -operand if sign == "-" else operand
        if current == "(":
            consume()
            result = expression()
            if current != ")":
                raise ValueError("Missing closing parenthesis.")
            consume()
            return result
        if current is not None and re.fullmatch("[0-9]+", current):
            return Fraction(int(consume()))
        raise ValueError("Expected a number or an opening parenthesis.")

    def product():
        result = value()
        while current in ("*", "/"):
            operation = OPERATIONS[consume()]
            result = operation(result, value())
        return result

    def expression():
        result = product()
        while current in ("+", "-"):
            operation = OPERATIONS[consume()]
            result = operation(result, product())
        return result

    try:
        answer = expression()
    except ZeroDivisionError:
        raise ValueError("Division by zero is undefined.") from None
    if current is not None:
        raise ValueError(f"Unexpected symbol {current!r}.")
    return answer
