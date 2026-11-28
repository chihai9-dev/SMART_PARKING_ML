using Microsoft.Data.SqlClient;
using Microsoft.Extensions.Configuration;
using System.Data;

namespace SmartParking.Infrastructure.Data;

public class DbConnectionFactory
{
    private readonly string _configuredConnectionString;
    private readonly object _lock = new();
    private string? _resolvedConnectionString;

    public DbConnectionFactory(IConfiguration configuration)
    {
        _configuredConnectionString =
            configuration.GetConnectionString("DefaultConnection")
            ?? throw new InvalidOperationException(
                "Không tìm thấy DefaultConnection.");
    }

    public IDbConnection CreateConnection()
    {
        return new SqlConnection(ResolveConnectionString());
    }

    private string ResolveConnectionString()
    {
        if (_resolvedConnectionString is not null)
            return _resolvedConnectionString;

        lock (_lock)
        {
            if (_resolvedConnectionString is not null)
                return _resolvedConnectionString;

            try
            {
                var builder = new SqlConnectionStringBuilder(_configuredConnectionString);
                var dataSource = builder.DataSource ?? string.Empty;

                if (dataSource.StartsWith(@"localhost\SQLEXPRESS", StringComparison.OrdinalIgnoreCase)
                    || dataSource.StartsWith(@".\SQLEXPRESS", StringComparison.OrdinalIgnoreCase)
                    || dataSource.Equals("localhost", StringComparison.OrdinalIgnoreCase))
                {
                    var candidates = new[]
                    {
                        dataSource,
                        @"localhost\SQLEXPRESS",
                        @"localhost\SQLEXPRESS04",
                        "localhost",
                        @"(localdb)\MSSQLLocalDB",
                    }.Distinct(StringComparer.OrdinalIgnoreCase);

                    foreach (var server in candidates)
                    {
                        var probeBuilder = new SqlConnectionStringBuilder(_configuredConnectionString)
                        {
                            DataSource = server,
                            ConnectTimeout = 2,
                        };
                        try
                        {
                            using var probe = new SqlConnection(probeBuilder.ConnectionString);
                            probe.Open();
                            var finalBuilder = new SqlConnectionStringBuilder(_configuredConnectionString)
                            {
                                DataSource = server,
                            };
                            _resolvedConnectionString = finalBuilder.ConnectionString;
                            return _resolvedConnectionString;
                        }
                        catch (SqlException)
                        {
                            // Thu tiep instance SQL Server cuc bo tiep theo
                        }
                    }

                    // Khong luu cache khi tat ca deu loi de tu dong ket noi ngay khi SQL Server duoc bat
                    return _configuredConnectionString;
                }
            }
            catch
            {
                // Dung chuoi ket noi goc neu khong phan tich duoc
            }

            _resolvedConnectionString = _configuredConnectionString;
            return _resolvedConnectionString;
        }
    }
}
