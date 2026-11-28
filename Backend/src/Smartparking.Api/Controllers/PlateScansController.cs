using System.Data.Common;
using Microsoft.AspNetCore.Mvc;
using SmartParking.Application.DTOs.PlateScans;
using SmartParking.Application.Interfaces;

namespace SmartParking.Api.Controllers;

[ApiController]
[Route("api/[controller]")]
public class PlateScansController : ControllerBase
{
    private readonly IPlateScanService _service;

    public PlateScansController(IPlateScanService service)
    {
        _service = service;
    }

    private ObjectResult DatabaseUnavailable(DbException ex) =>
        StatusCode(503, new
        {
            message = "Backend API đã chạy nhưng chưa kết nối được SQL Server. " +
                      "Hãy kiểm tra dịch vụ SQL Server đang bật, chuỗi DefaultConnection trong appsettings.json " +
                      "và đã chạy script database/init_smartparking_sqlserver.sql. Chi tiết: " + ex.Message
        });

    [HttpGet]
    public async Task<IActionResult> GetAll([FromQuery] string? search)
    {
        try
        {
            var list = await _service.GetAllAsync(search);
            return Ok(list);
        }
        catch (DbException ex)
        {
            return DatabaseUnavailable(ex);
        }
    }

    [HttpGet("stats")]
    public async Task<IActionResult> GetStats()
    {
        try
        {
            var stats = await _service.GetStatsAsync();
            return Ok(stats);
        }
        catch (DbException ex)
        {
            return DatabaseUnavailable(ex);
        }
    }

    [HttpGet("{id:long}")]
    public async Task<IActionResult> GetById(long id)
    {
        try
        {
            var scan = await _service.GetByIdAsync(id);
            if (scan == null)
            {
                return NotFound(new { message = "Không tìm thấy lượt nhận diện." });
            }
            return Ok(scan);
        }
        catch (DbException ex)
        {
            return DatabaseUnavailable(ex);
        }
    }

    [HttpPost]
    public async Task<IActionResult> Create([FromBody] CreatePlateScanRequest request)
    {
        try
        {
            var created = await _service.CreateAsync(request);
            return CreatedAtAction(nameof(GetById), new { id = created.ScanId }, created);
        }
        catch (ArgumentException ex)
        {
            return BadRequest(new { message = ex.Message });
        }
        catch (DbException ex)
        {
            return DatabaseUnavailable(ex);
        }
    }

    [HttpDelete("{id:long}")]
    public async Task<IActionResult> Delete(long id)
    {
        try
        {
            var deleted = await _service.DeleteAsync(id);
            if (!deleted)
            {
                return NotFound(new { message = "Không tìm thấy bản ghi để xóa." });
            }
            return Ok(new { message = "Xóa bản ghi thành công." });
        }
        catch (DbException ex)
        {
            return DatabaseUnavailable(ex);
        }
    }
}
