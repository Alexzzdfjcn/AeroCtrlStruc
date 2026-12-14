import fs from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const [modulePath,input,output] = process.argv.slice(2);
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(modulePath).href);
const data=JSON.parse(await fs.readFile(input,'utf8'));
const workbook=Workbook.create();
for (const table of data.tables) {
  const sheet=workbook.worksheets.add(table.name);
  const fields=Object.keys(table.rows[0]);
  const values=[fields,...table.rows.map(row=>fields.map(k=>row[k]))];
  const range=sheet.getRangeByIndexes(0,0,values.length,fields.length);
  range.values=values;
  range.format.font={name:'Arial',size:10};
  range.format.columnWidth=18;
  range.format.rowHeight=20;
  sheet.getRangeByIndexes(1,0,table.rows.length,fields.length).setNumberFormat('0.000000');
  for (const key of ['shape_id','nonstructural_mass_kg']) {
    if (fields.includes(key))sheet.getRangeByIndexes(1,fields.indexOf(key),table.rows.length,1).setNumberFormat('0');
  }
  sheet.showGridLines=false;
  sheet.freezePanes.freezeRows(1);
  sheet.freezePanes.freezeColumns(4);
  let n=fields.length,end='';
  while(n){end=String.fromCharCode(65+(n-1)%26)+end;n=Math.floor((n-1)/26);}
  sheet.tables.add('A1:'+end+values.length,true,table.name==='模型系数'?'AeroModel':'StructureMass');
  sheet.getRangeByIndexes(0,0,1,fields.length).format={fill:'#24445C',font:{name:'Arial',size:10,color:'#FFFFFF',bold:true},wrapText:true,rowHeight:34,horizontalAlignment:'center',verticalAlignment:'center'};
}
workbook.recalculate();
console.log((await workbook.inspect({kind:'table',range:'模型系数!A1:H4',include:'values',tableMaxRows:4,tableMaxCols:8,maxChars:2000})).ndjson);
console.log((await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!',options:{useRegex:true,maxResults:20},maxChars:1000})).ndjson);
for (const name of ['模型系数','结构质量']) {
  const preview=await workbook.render({sheetName:name,range:'A1:H8',scale:1.5,format:'png'});
  await fs.writeFile(input.replace('workbook_tables.json',name==='模型系数'?'coefficients_preview.png':'mass_preview.png'),new Uint8Array(await preview.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(workbook)).save(output);
console.log('Workbook exported: '+output);
