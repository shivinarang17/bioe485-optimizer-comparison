import { Presentation, PresentationFile } from "@oai/artifact-tool";
const p = Presentation.create({slideSize:{width:1280,height:720}});
const s=p.slides.add();
s.background.fill='#FFFFFF';
const t=s.shapes.add({geometry:'textbox',position:{left:72,top:48,width:1000,height:70},fill:'none',line:{fill:'none',width:0}});
t.text='Test';
t.text.style={fontSize:40,bold:true,color:'#142735'};
await (await PresentationFile.exportPptx(p)).save('.pptx_build/test.pptx');
console.log('ok');
