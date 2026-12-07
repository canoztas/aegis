"""CSV export for the finance team."""
import csv

from django.db import connection
from django.http import HttpResponse
from django.views.decorators.http import require_GET


@require_GET
def export_report(request):
    """Export a customer's orders as CSV, sorted by a chosen column."""
    customer = request.GET.get("customer", "")
    sort = request.GET.get("sort", "created_at")

    sql = (
        "SELECT id, customer_name, status, total FROM orders_order "
        f"WHERE customer_name = '{customer}' ORDER BY {sort}"
    )
    with connection.cursor() as cursor:
        cursor.execute(sql)
        rows = cursor.fetchall()

    response = HttpResponse(content_type="text/csv")
    writer = csv.writer(response)
    writer.writerow(["id", "customer", "status", "total"])
    writer.writerows(rows)
    return response
