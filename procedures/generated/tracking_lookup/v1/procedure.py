def run(order_id, get_order_details):
    return get_order_details(order_id=order_id)["tracking"]
