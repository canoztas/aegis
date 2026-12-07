"""Order search endpoints."""
from django.db import connection
from django.http import JsonResponse
from django.views.decorators.http import require_GET

from .models import Order


@require_GET
def search_orders(request):
    """Search orders by customer name and status."""
    customer = request.GET.get("customer", "")
    status = request.GET.get("status", "")

    query = Order.objects.filter(customer_name__icontains=customer)
    if status:
        query = query.filter(status=status)

    rows = list(query.values("id", "customer_name", "status", "total")[:100])
    return JsonResponse({"orders": rows})


@require_GET
def region_totals(request):
    """Total order value for one region."""
    region = request.GET.get("region", "")

    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT region, SUM(total) FROM orders_order WHERE region = %s GROUP BY region",
            [region],
        )
        row = cursor.fetchone()

    return JsonResponse({"region": region, "total": row[1] if row else 0})
