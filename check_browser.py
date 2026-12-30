"""Run with Playwright, Chrome and local Inkbook profiles installed."""
import io
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch
from playwright.sync_api import sync_playwright, expect
from werkzeug.serving import make_server
import app
import notebook_ocr

def exercise(page, url):
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_default_timeout(25000)
    page.goto(url)
    loc=lambda k:page.locator('#'+k)
    def ready():
        expect(loc('save')).to_be_visible(timeout=25000)
        page.wait_for_function('document.querySelector("#view").naturalWidth>0')
    expect(loc('read')).to_be_hidden()
    loc('words').fill('Bright zebras quickly jump over lazy foxes')
    ready()
    loc('settings').locator('summary').click()
    for m in app.MODELS:
        loc('model').select_option(m)
        ready()
    assert loc('weights').count()==0
    for k,v in [('size','1.5'),('title','yes')]:
        loc(k).select_option(v)
        ready()
    for k in ['letters','wordGap','intensity','smoothness']:
        loc(k).press('ArrowRight')
        ready()
    expect(loc('inkValue')).to_have_text('105%')
    expect(loc('smoothValue')).to_have_text('60%')
    loc('reset').click()
    expect(loc('smoothValue')).to_have_text('55% (D)')
    expect(loc('inkValue')).to_have_text('100%')
    ready()
    assert loc('letters').input_value()=='0' and loc('wordGap').input_value()=='6'
    with page.expect_download() as event:page.get_by_text('sample sheet',exact=True).click()
    sheet=app.pdf.open(str(event.value.path()),filetype='pdf')
    for c,x,y in app.cells():sheet[0].insert_text((x+20,y+39),c,fontsize=27)
    loc('samples').set_input_files(dict(name='filled.pdf',mimeType='application/pdf',buffer=sheet.tobytes()))
    ready()
    expect(loc('model')).to_be_disabled()
    loc('remove').click()
    ready()
    expect(loc('model')).to_be_enabled()
    loc('words').fill('Test\n'*38)
    ready()
    loc('next').click()
    expect(loc('counter')).to_contain_text('Page 2')
    loc('prev').click()
    expect(loc('counter')).to_contain_text('Page 1')
    with page.expect_download() as event:loc('save').click()
    assert len(app.pdf.open(str(event.value.path()),filetype='pdf'))>1
    scan=app.pdf.open()
    scan.new_page(width=600,height=250).insert_text((40,100),'Hello world',fontsize=40)
    loc('source').set_input_files(dict(name='ocr.png',mimeType='image/png',buffer=scan[0].get_pixmap().tobytes()))
    loc('reader').select_option('standard')
    page.once('dialog',lambda dialog:dialog.dismiss())
    loc('read').click()
    assert 'Test' in loc('words').input_value()
    loc('words').fill('')
    loc('read').click()
    expect(loc('readStatus')).to_contain_text('Standard OCR',timeout=25000)
    print('OCR:',repr(loc('words').input_value()))
    assert loc('words').input_value().strip()
    loc('words').fill('Hello reader')
    loc('remember').click()
    expect(loc('readStatus')).to_contain_text('Saved on')
    loc('words').fill('')
    loc('reader').select_option('auto')
    loc('read').click()
    expect(loc('words')).to_have_value('Hello reader')
    ready()
    for width in (1280,390):
        page.set_viewport_size(dict(width=width,height=850))
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=f'data/browser-{width}.png',full_page=True)
    assert not errors,errors
    print('Browser flow passed')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,patch.object(notebook_ocr,'ROOT',Path(tmp)),sync_playwright() as pw:
        server=make_server('127.0.0.1',0,app.app,threaded=True)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        browser=pw.chromium.launch(channel='chrome',headless=True)
        try:exercise(browser.new_page(),f'http://127.0.0.1:{server.server_port}/')
        finally:
            browser.close()
            server.shutdown()
